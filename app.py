"""
TECO Charging Desk: a Streamlit front end for the multi-agent complaint team.

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud, with GROQ_API_KEY in the app's Secrets.
"""

import os
import time

import streamlit as st

import matrixx_mock as mx
from agents import AUTHORITY_LIMIT_INR, MODEL_NAME, build_graph, initial_state

st.set_page_config(page_title="TECO Charging Desk", page_icon=None, layout="wide")

SCENARIOS = {
    "Asha Menon: charged twice for a data pack": (
        "98450-00101",
        "I bought the 5GB add-on pack yesterday night and got charged Rs 99 two times. My account shows "
        "Rs 198 gone, but I got only one pack. Please fix this.",
    ),
    "Ravi Kumar: no data after paying for the 20GB renewal": (
        "98450-00102",
        "I renewed my 20GB plan on 1st December and paid Rs 499. My phone has had no data since yesterday. "
        "I have paid, please restore it.",
    ),
    "Priya Nair: roaming charged at the old rate": (
        "98450-00103",
        "I used about 500 MB while roaming last week and was charged Rs 750. My roaming plan says "
        "50 paise per MB. Why is it so high?",
    ),
}

ROLES = {
    "L1 support agent (can credit up to Rs " + str(AUTHORITY_LIMIT_INR["L1"]) + ")": "L1",
    "L2 specialist (can credit up to Rs " + str(AUTHORITY_LIMIT_INR["L2"]) + ")": "L2",
}

ACTION_LABELS = {
    "refund_wallet": "Refund to wallet",
    "credit_difference": "Credit the difference",
    "reprovision_bucket": "Restore data bucket",
    "escalate": "Escalate to specialists",
}

ARCHITECTURE = """
digraph team {
  rankdir=LR;
  graph [fontname="Helvetica", bgcolor="transparent"];
  node [shape=box, style="rounded,filled", fillcolor="#EEF4FF", color="#4A6FA5", fontname="Helvetica", fontsize=11];
  edge [fontname="Helvetica", fontsize=10, color="#555555"];
  complaint [label="Customer\\ncomplaint", shape=oval, fillcolor="#FFF4E5", color="#C98A2E"];
  supervisor [label="Supervisor\\nplans and dispatches", fillcolor="#E8F5E9", color="#3D8B5A"];
  event [label="Event analyst\\ncharging events"];
  balance [label="Balance auditor\\nwallet, buckets, faults"];
  tariff [label="Tariff checker\\nre-rates usage"];
  resolver [label="Resolver (maker)\\nproposes an action", fillcolor="#FCE4EC", color="#B0457A"];
  checker [label="Checker\\npolicy rules, then model", fillcolor="#FCE4EC", color="#B0457A"];
  writer [label="Customer writer", fillcolor="#F3E5F5", color="#7B4FA0"];
  done [label="Reply and audit trail", shape=oval, fillcolor="#FFF4E5", color="#C98A2E"];
  complaint -> supervisor;
  supervisor -> event [label="parallel"];
  supervisor -> balance;
  supervisor -> tariff;
  event -> supervisor [label="report back", style=dashed];
  balance -> supervisor [style=dashed];
  tariff -> supervisor [style=dashed];
  supervisor -> resolver [label="enough evidence"];
  resolver -> checker;
  checker -> resolver [label="reject (max 2)", style=dashed, color="#B0457A"];
  checker -> writer [label="approve"];
  writer -> done;
}
"""


def get_api_key():
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = ""
    if not key:
        key = os.environ.get("GROQ_API_KEY", "")
    return str(key).strip()


@st.cache_resource(show_spinner=False)
def load_team(api_key):
    return build_graph(api_key)


def load_scenario():
    st.session_state.complaint = SCENARIOS[st.session_state.scenario][1]
    st.session_state.pop("result", None)


def render_result(result):
    state = result["state"]
    res = state["resolution"]
    timings = state["timings"]
    specialist_seconds = [t["seconds"] for t in timings]

    st.subheader("Outcome")
    if state["passed"]:
        st.success(state["final_status"])
    else:
        st.warning(state["final_status"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Action", ACTION_LABELS.get(res.get("action", ""), "none"))
    c2.metric("Credit to customer", "Rs " + str(res.get("amount_inr", 0)))
    c3.metric("Subscribers affected", str(res.get("blast_radius", "?")))
    c4.metric("Tool calls by specialists", str(len(state["tool_calls"])))

    tab_findings, tab_decision, tab_reply, tab_activity = st.tabs(
        ["Specialist findings", "Decision and checks", "Customer reply", "Activity"]
    )

    with tab_findings:
        for finding in state["findings"]:
            st.markdown(finding)
            st.divider()

    with tab_decision:
        st.markdown("**Reason for the team:** " + res.get("reason", ""))
        st.markdown("**Evidence the decision points to:**")
        for ref in res.get("evidence_refs", []):
            st.markdown("- `" + ref + "`")
        st.markdown("**Checker**")
        if state["violations"]:
            for problem in state["violations"]:
                st.markdown("- " + problem)
        st.caption("Checker note: " + state["review_note"])
        st.caption("Rules: money actions above Rs " + str(AUTHORITY_LIMIT_INR["L1"]) + " need an L2 specialist. "
                   "Faults that touch more than one subscriber must be escalated.")

    with tab_reply:
        st.text_area("Draft reply to the customer", value=state["customer_message"], height=160)

    with tab_activity:
        if specialist_seconds:
            st.markdown("**Specialist run times**")
            st.table(timings)
            st.caption(
                "Specialists chosen in the same round run in parallel, so that round waits only for the slowest one. "
                "Specialist time added up across the run: " + str(round(sum(specialist_seconds), 1)) + "s."
            )
        st.markdown("**Tool calls**")
        if state["tool_calls"]:
            st.code("\n".join(state["tool_calls"]), language=None)
        else:
            st.caption("No tool calls.")
        st.markdown("**Team log**")
        for line in state["trace"]:
            st.markdown("- " + line)


# ------------------------------------------------------------------ page

st.title("TECO Charging Desk")
st.caption("A multi-agent team for Matrixx charging complaints. Model: " + MODEL_NAME
           + " on Groq. Subscribers and records are synthetic.")

api_key = get_api_key()
if not api_key:
    st.error("No GROQ_API_KEY found. Add it to .streamlit/secrets.toml on your computer, "
             "or to the app's Secrets on Streamlit Community Cloud.")
    st.stop()

if "scenario" not in st.session_state:
    st.session_state.scenario = list(SCENARIOS)[0]
if "complaint" not in st.session_state:
    load_scenario()

with st.sidebar:
    st.subheader("Case")
    st.selectbox("Example case", list(SCENARIOS), key="scenario", on_change=load_scenario)
    role_label = st.radio("Your role", list(ROLES), key="role")
    st.divider()
    st.subheader("Why several agents")
    st.markdown(
        "- **Parallel:** the three specialists check events, balances and tariffs at the same time.\n"
        "- **Specialised:** each has its own tools and its own job.\n"
        "- **Supervised:** the supervisor sees what is still missing and sends the team back for more.\n"
        "- **Maker-checker:** whoever proposes a credit is not the one who approves it. "
        "Hard limits are enforced in code, not left to a model's judgement."
    )
    with st.expander("How the team is wired"):
        st.graphviz_chart(ARCHITECTURE)

msisdn, _ = SCENARIOS[st.session_state.scenario]
subscriber = mx.SUBSCRIBERS[msisdn]

left, right = st.columns([3, 2])
with left:
    st.text_area("Customer complaint", key="complaint", height=120)
with right:
    st.markdown("**" + subscriber["name"] + "** · " + msisdn + " · plan " + subscriber["plan"])
    st.metric("Wallet balance", "Rs " + str(subscriber["wallet_inr"]))

run = st.button("Run the team", type="primary")

if run:
    complaint = st.session_state.complaint.strip()
    if complaint == "":
        st.warning("Write the customer's complaint first.")
    else:
        team = load_team(api_key)
        started = time.perf_counter()
        final_state = None
        elapsed = 0.0
        try:
            with st.status("The team is working...", expanded=True) as status:
                for mode, chunk in team.stream(
                    initial_state(msisdn, complaint, ROLES[role_label]),
                    stream_mode=["updates", "values"],
                    config={"recursion_limit": 60},
                ):
                    if mode == "updates":
                        for _node, update in chunk.items():
                            for line in update.get("trace", []):
                                st.write(line)
                    else:
                        final_state = chunk
                elapsed = time.perf_counter() - started
                status.update(label="Team finished in " + str(round(elapsed)) + "s", state="complete",
                              expanded=False)
        except Exception as error:
            st.error("The team could not finish: " + str(error).split("\n")[0])
            if "429" in str(error):
                st.info("Groq's free limit was reached. Wait a minute and run the team again.")
            final_state = None

        if final_state is not None:
            st.session_state.result = {"state": final_state, "elapsed": elapsed}

if "result" in st.session_state:
    render_result(st.session_state.result)

st.caption("Synthetic data only. Not connected to any TECO system. Every action still needs a person to confirm it.")
