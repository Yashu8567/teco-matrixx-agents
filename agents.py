"""
The multi-agent team that works one TECO charging complaint.

Shape of the team (LangGraph):

  complaint -> supervisor --fan-out in parallel--> event_analyst
                   ^                               balance_auditor    (tool-using specialists)
                   |                               tariff_checker
                   +----------- join -------------+
                   |
                   v  enough evidence
              resolver (maker) -> checker  (policy rules first, then LLM review)
                   ^                 |
                   +---- reject -----+     at most 2 revisions, then forced escalation
                                     |
                                     v  approved
                            customer_writer -> END
"""

import json
import operator
import time
from typing import Annotated, Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

import matrixx_mock as mx

MODEL_NAME = "openai/gpt-oss-120b"     # open-weight model, hosted by Groq
MAX_SUPERVISOR_ROUNDS = 2
MAX_REVISIONS = 2
AUTHORITY_LIMIT_INR = {"L1": 500, "L2": 2000}
MONEY_ACTIONS = {"refund_wallet", "credit_difference"}
SPECIALISTS = ["event_analyst", "balance_auditor", "tariff_checker"]
LABELS = {
    "event_analyst": "Event analyst",
    "balance_auditor": "Balance auditor",
    "tariff_checker": "Tariff checker",
}


# ------------------------------------------------------------- structured outputs

class Dispatch(BaseModel):
    workers: list[Literal["event_analyst", "balance_auditor", "tariff_checker"]] = Field(
        description="specialists to run next, in parallel. Empty list when the findings already explain the complaint."
    )
    reason: str = Field(description="one sentence: why these specialists, or why the evidence is enough")


class Resolution(BaseModel):
    action: Literal["refund_wallet", "credit_difference", "reprovision_bucket", "escalate"] = Field(
        description="refund_wallet: money back for a duplicate or wrong debit. "
                    "credit_difference: credit the gap when a charge was rated wrong. "
                    "reprovision_bucket: restore a missing or expired bucket, no money moves. "
                    "escalate: send to the specialist team, for systemic faults or anything not provable."
    )
    amount_inr: int = Field(description="whole rupees to credit back; 0 when no money moves")
    blast_radius: int = Field(description="how many subscribers share this fault; 1 when only this customer")
    evidence_refs: list[str] = Field(description="session ids or ledger refs taken from the findings. Never invent one.")
    reason: str = Field(description="two sentences for the audit log")


class Review(BaseModel):
    passed: bool = Field(description="true only if the findings fully support this action and amount")
    note: str = Field(description="what is missing or wrong, one sentence, or 'fine'")


# ------------------------------------------------------------------ shared state

class CaseState(TypedDict):
    msisdn: str
    complaint: str
    role: str
    round: int
    next_workers: list
    ran: Annotated[list, operator.add]
    findings: Annotated[list, operator.add]
    tool_calls: Annotated[list, operator.add]
    timings: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]
    resolution: dict
    revisions: int
    violations: list
    review_note: str
    passed: bool
    final_status: str
    customer_message: str


def initial_state(msisdn, complaint, role):
    return {"msisdn": msisdn, "complaint": complaint, "role": role, "round": 0, "next_workers": [],
            "ran": [], "findings": [], "tool_calls": [], "timings": [], "trace": [],
            "resolution": {}, "revisions": 0, "violations": [], "review_note": "",
            "passed": False, "final_status": "", "customer_message": ""}


# ---------------------------------------------------------------- helper functions

def text_of(message):
    content = message.content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(part.get("text", ""))
            else:
                parts.append(str(part))
        return "".join(parts).strip()
    return str(content).strip()


def make_model(api_key, answer_tokens, effort):
    # gpt-oss thinks before it answers, and the thinking counts towards max_tokens.
    # So we leave room for the thinking on top of the answer length.
    thinking_room = 700 if effort == "low" else 1500
    return ChatGroq(model=MODEL_NAME, api_key=api_key, temperature=0,
                    max_tokens=answer_tokens + thinking_room, reasoning_effort=effort, max_retries=8)


RETRYABLE_MARKERS = ("output_parse_failed", "failed_generation", "tool_use_failed", "did not call a tool")


def with_retries(call, attempts=4):
    """gpt-oss sometimes writes a tool call or JSON that Groq cannot parse, or answers in text when a
    tool call was required. Retrying usually fixes it. Any other error is raised straight away."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as error:
            text = str(error)
            if not any(marker in text for marker in RETRYABLE_MARKERS):
                raise
            last_error = error
            time.sleep(1.5 * attempt)
    raise last_error


def policy_violations(res, role):
    """Hard rules. No model can talk its way past these."""
    problems = []
    action = res["action"]
    amount = res["amount_inr"]
    limit = AUTHORITY_LIMIT_INR[role]
    if action in MONEY_ACTIONS:
        if amount <= 0:
            problems.append("A money action needs an amount above zero.")
        if len(res["evidence_refs"]) == 0:
            problems.append("A money action needs at least one evidence reference from the findings.")
        if amount > limit:
            problems.append("Rs " + str(amount) + " is above the " + role + " limit of Rs " + str(limit)
                            + ". Escalate instead.")
    if res["blast_radius"] > 1 and action != "escalate":
        problems.append("The fault touches " + str(res["blast_radius"]) + " subscribers. Systemic faults go to the "
                        "specialist team, not one customer at a time.")
    return problems


# ------------------------------------------------------------------ the team

def build_graph(api_key):
    worker_model = make_model(api_key, answer_tokens=1200, effort="low")
    thinking_model = make_model(api_key, answer_tokens=1800, effort="medium")
    writer_model = make_model(api_key, answer_tokens=400, effort="low")

    # Specialists: each is a tool-using agent with its own tools and its own job.
    event_agent = create_agent(
        model=worker_model,
        tools=[mx.search_events, mx.get_event],
        system_prompt="You are the charging event analyst on TECO's Matrixx support desk. Pull the "
                      "subscriber's recent charging events and read them closely: duplicate order "
                      "references, repeated requests, result codes that explain a block, and charges "
                      "that do not fit the usage. Cite session ids. Report facts only, in at most six short lines.",
    )
    balance_agent = create_agent(
        model=worker_model,
        tools=[mx.get_balances, mx.get_ledger, mx.find_affected_subscribers],
        system_prompt="You are the balance and provisioning auditor on TECO's Matrixx support desk. Check the "
                      "wallet, buckets and ledger. Look for debits with no matching bucket, expired or missing "
                      "buckets, and provisioning faults. If a fault might be systemic, check how many subscribers "
                      "it touched. Report facts only, in at most six short lines, with ledger refs.",
    )
    tariff_agent = create_agent(
        model=worker_model,
        tools=[mx.get_subscription, mx.rate_event],
        system_prompt="You are the tariff and rating checker on TECO's Matrixx support desk. Check the "
                      "subscriber's plan and tariff bindings. For every charged usage event, re-rate it at the "
                      "active tariff and compare. Say whether the customer was charged the right amount. "
                      "Report facts only, in at most six short lines, with session ids.",
    )
    agents = {"event_analyst": event_agent, "balance_auditor": balance_agent, "tariff_checker": tariff_agent}

    supervisor_llm = thinking_model.with_structured_output(Dispatch)
    resolver_llm = thinking_model.with_structured_output(Resolution)
    reviewer_llm = thinking_model.with_structured_output(Review)

    def supervisor(state):
        if state["round"] >= MAX_SUPERVISOR_ROUNDS:
            return {"next_workers": [], "trace": ["supervisor: round limit reached, moving on to the resolver"]}
        available = [name for name in SPECIALISTS if name not in state["ran"]]
        if len(available) == 0:
            return {"next_workers": [], "round": state["round"] + 1,
                    "trace": ["supervisor: every specialist has reported, moving on to the resolver"]}
        findings = "\n\n".join(state["findings"]) or "(none yet)"
        prompt = (
            "You lead a team that investigates a telecom charging complaint. Specialists:\n"
            "- event_analyst: charging events (CCR/CCA), duplicates, result codes\n"
            "- balance_auditor: wallet, buckets, ledger, provisioning faults, how many subscribers a fault touched\n"
            "- tariff_checker: plan bindings and re-rating of charged usage\n"
            "Choose which specialists to run next. Name several at once when their checks are independent. "
            "Return an empty list when the findings already explain the complaint. "
            "Choose only from the available list.\n\n"
            "Already ran: " + (", ".join(state["ran"]) or "nothing") + "\n"
            "Available: " + ", ".join(available) + "\n\n"
            "Complaint (subscriber " + state["msisdn"] + "):\n" + state["complaint"] + "\n\n"
            "Findings so far:\n" + findings
        )
        try:
            decision = with_retries(lambda: supervisor_llm.invoke(prompt))
            workers = [w for w in dict.fromkeys(decision.workers) if w in available]
            reason = decision.reason
        except Exception as error:
            # If the supervisor's model call keeps failing, run every specialist once so the case still moves.
            workers = list(available) if state["round"] == 0 else []
            reason = "model error (" + type(error).__name__ + "), using the fallback plan"
        if state["round"] == 0 and len(workers) == 0:
            workers = list(available)
        label = ", ".join(workers) if workers else "enough evidence, no more specialists"
        return {"next_workers": workers, "round": state["round"] + 1,
                "trace": ["supervisor round " + str(state["round"] + 1) + ": " + label + ". " + reason]}

    def route_after_supervisor(state):
        if len(state["next_workers"]) == 0:
            return "resolver"
        # Fan out: every chosen specialist starts at the same time.
        return [Send(name, {"msisdn": state["msisdn"], "complaint": state["complaint"],
                            "role": state["role"], "findings": state["findings"]})
                for name in state["next_workers"]]

    def make_worker(name):
        agent = agents[name]

        def worker(state):
            started = time.perf_counter()
            prior = "\n\n".join(state["findings"]) or "(none yet)"
            request = ("Subscriber: " + state["msisdn"] + "\nComplaint: " + state["complaint"] + "\n"
                       "Findings from the team so far:\n" + prior + "\n\nRun your checks now.")
            label = LABELS[name]
            try:
                result = with_retries(lambda: agent.invoke({"messages": [HumanMessage(content=request)]}))
            except Exception as error:
                # One specialist failing must not sink the case. The team carries on without it.
                seconds = round(time.perf_counter() - started, 1)
                note = ("Could not finish the checks automatically (" + type(error).__name__ + ": "
                        + str(error).split("\n")[0][:160] + "). Treat this area as unverified.")
                return {"ran": [name], "findings": ["**" + label + "**\n\n" + note], "tool_calls": [],
                        "timings": [{"worker": label, "seconds": seconds, "tool_calls": 0}],
                        "trace": [label + " failed after " + str(seconds) + "s, team continues without it"]}
            seconds = round(time.perf_counter() - started, 1)
            calls = []
            for message in result["messages"]:
                for call in getattr(message, "tool_calls", None) or []:
                    calls.append(LABELS[name] + ": " + call["name"] + "(" + json.dumps(call["args"]) + ")")
            answer = text_of(result["messages"][-1])
            return {"ran": [name],
                    "findings": ["**" + label + "**\n\n" + answer],
                    "tool_calls": calls,
                    "timings": [{"worker": label, "seconds": seconds, "tool_calls": len(calls)}],
                    "trace": [label + " finished in " + str(seconds) + "s using " + str(len(calls)) + " tool call(s)"]}
        return worker

    def resolver(state):
        revising = state["revisions"] > 0
        feedback = ""
        if revising:
            feedback = ("\n\nThe checker rejected your last proposal. Fix exactly this and propose again:\n- "
                        + "\n- ".join(state["violations"]))
            if state["review_note"]:
                feedback = feedback + "\nChecker note: " + state["review_note"]
        findings = "\n\n".join(state["findings"]) or "(none)"
        prompt = (
            "You are the resolver on a telecom charging support desk. Propose one corrective action that the "
            "findings prove. Use the action that fits best:\n"
            "- refund_wallet: money back for a duplicate or wrongly charged debit\n"
            "- credit_difference: the gap when a usage event was rated at the wrong tariff\n"
            "- reprovision_bucket: restore a missing or expired bucket (no money)\n"
            "- escalate: a systemic fault, or anything the findings do not prove\n"
            "Only cite evidence references that appear in the findings. Amounts in whole rupees.\n"
            "blast_radius: if any finding says a fault was checked and touched N subscribers, set blast_radius to N. "
            "Only use 1 when the findings show the problem is this customer's alone.\n\n"
            "Complaint: " + state["complaint"] + "\n\nFindings:\n" + findings + feedback
        )
        res = with_retries(lambda: resolver_llm.invoke(prompt)).model_dump()
        label = "revision " + str(state["revisions"]) if revising else "first proposal"
        return {"resolution": res,
                "trace": ["resolver (" + label + "): " + res["action"] + ", Rs " + str(res["amount_inr"])
                          + ", blast radius " + str(res["blast_radius"])]}

    def checker(state):
        res = state["resolution"]
        problems = policy_violations(res, state["role"])
        if len(problems) > 0:
            passed = False
            violations = problems
            review_note = "Not reviewed by the model: a policy rule failed first."
            verdict = "rule check FAILED"
        else:
            findings = "\n\n".join(state["findings"])
            review = with_retries(lambda: reviewer_llm.invoke(
                "You are the checker. You did not make this proposal. Decide whether the findings prove the "
                "proposed action and amount. Pass only if the evidence supports it fully. "
                "Also check the blast radius: if any finding says a fault touched more than one subscriber, "
                "the action must be escalate, so fail the proposal.\n\n"
                "Complaint: " + state["complaint"] + "\n\nFindings:\n" + findings + "\n\n"
                "Proposal: " + res["action"] + ", Rs " + str(res["amount_inr"]) + ", evidence "
                + ", ".join(res["evidence_refs"]) + ". Reason: " + res["reason"]
            ))
            passed = review.passed
            violations = [] if passed else [review.note]
            review_note = review.note
            verdict = "rule check passed, model review " + ("PASSED" if passed else "FAILED")
        update = {"passed": passed, "violations": violations, "review_note": review_note,
                  "trace": ["checker: " + verdict]}
        if passed:
            update["final_status"] = "Approved by the checker after " + str(state["revisions"]) + " revision(s)."
        else:
            update["revisions"] = state["revisions"] + 1
        return update

    def route_after_checker(state):
        if state["passed"]:
            return "customer_writer"
        if state["revisions"] <= MAX_REVISIONS:
            return "resolver"
        return "force_escalate"

    def force_escalate(state):
        res = dict(state["resolution"])
        res["action"] = "escalate"
        res["amount_inr"] = 0
        return {"resolution": res, "passed": False,
                "final_status": "Not approved after " + str(MAX_REVISIONS) + " revisions. Sent to the specialist team.",
                "trace": ["checker: out of revisions, escalating"]}

    def customer_writer(state):
        res = state["resolution"]
        amount_line = ("A refund of Rs " + str(res["amount_inr"]) + " is being credited."
                       if res["action"] in MONEY_ACTIONS else "")
        reply = with_retries(lambda: writer_model.invoke(
            "Write a short message to a telecom customer about their complaint. Four sentences at most. "
            "Plain English, warm, no system names, no codes, no internal refs. Never promise a time frame: "
            "do not use words like shortly, soon, today, within, or by a date. "
            "Say what we found, what we are doing, and the amount if money is returned. "
            "If the action is escalate, say our specialist team is looking at it and will update them.\n\n"
            "Customer's complaint: " + state["complaint"] + "\n"
            "Action: " + res["action"] + ". " + amount_line + "\n"
            "Reason for the team: " + res["reason"]
        ))
        return {"customer_message": text_of(reply),
                "trace": ["customer writer drafted the reply"]}

    builder = StateGraph(CaseState)
    builder.add_node("supervisor", supervisor)
    for name in SPECIALISTS:
        builder.add_node(name, make_worker(name))
    builder.add_node("resolver", resolver)
    builder.add_node("checker", checker)
    builder.add_node("force_escalate", force_escalate)
    builder.add_node("customer_writer", customer_writer)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route_after_supervisor, SPECIALISTS + ["resolver"])
    for name in SPECIALISTS:
        builder.add_edge(name, "supervisor")
    builder.add_edge("resolver", "checker")
    builder.add_conditional_edges("checker", route_after_checker,
                                  ["customer_writer", "resolver", "force_escalate"])
    builder.add_edge("force_escalate", "customer_writer")
    builder.add_edge("customer_writer", END)
    return builder.compile()
