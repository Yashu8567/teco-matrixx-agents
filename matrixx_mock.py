"""
Synthetic Matrixx-style charging data for the demo.

A real Matrixx deployment runs inside TECO's network and cannot be shared, so this
file copies the shape of what a charging support engineer looks at:

- charging events: the Diameter CCR/CCA exchange, with result codes and node notes
- wallet, buckets and the ledger of every debit and credit
- each subscriber's plan and the tariff version it is bound to
- the provisioning fault log

Every subscriber, amount and fault here is invented for the demo.
The tools below are named after the jobs a real support tool performs,
so the agents can later be pointed at a live system.
"""

from datetime import date, datetime

from langchain_core.tools import tool

TODAY = date(2026, 12, 12)

ACTIVE_TARIFF_VERSION = {"ROAM-DATA": 3, "DATA": 1, "ADDON-5GB": 1, "DATA-BUNDLE-20GB": 1}

TARIFFS = {
    ("ROAM-DATA", 2): {"per_mb_inr": 1.50},
    ("ROAM-DATA", 3): {"per_mb_inr": 0.50},
    ("DATA", 1): {"per_mb_inr": 0.20},
    ("ADDON-5GB", 1): {"flat_inr": 99},
    ("DATA-BUNDLE-20GB", 1): {"flat_inr": 499},
}

SUBSCRIBERS = {
    "98450-00101": {
        "name": "Asha Menon",
        "plan": "PRE-GOLD-299",
        "bindings": {"ADDON-5GB": 1, "DATA": 1},
        "wallet_inr": 22,
        "buckets": [
            {"name": "DATA-10GB", "allocated_mb": 10240, "used_mb": 3410, "expires": "2027-01-05", "status": "ACTIVE"},
            {"name": "ADDON-5GB", "allocated_mb": 5120, "used_mb": 0, "expires": "2026-12-18", "status": "ACTIVE"},
        ],
        "ledger": [
            {"ref": "LDG-6590", "time": "2026-12-10 22:10:00", "type": "CREDIT", "amount_inr": 200,
             "order_ref": "RCH-3311", "note": "Recharge via app"},
            {"ref": "LDG-6601", "time": "2026-12-11 19:04:12", "type": "DEBIT", "amount_inr": 99,
             "order_ref": "ORD-88213", "note": "ADDON-5GB pack; bucket ADDON-5GB created"},
            {"ref": "LDG-6602", "time": "2026-12-11 19:04:15", "type": "DEBIT", "amount_inr": 99,
             "order_ref": "ORD-88213", "note": "ADDON-5GB pack; no bucket created"},
        ],
        "provisioning": [],
    },
    "98450-00102": {
        "name": "Ravi Kumar",
        "plan": "PRE-FAMILY-499",
        "bindings": {"DATA-BUNDLE-20GB": 1, "DATA": 1},
        "wallet_inr": 40,
        "buckets": [
            {"name": "DATA-20GB", "allocated_mb": 20480, "used_mb": 20480, "expires": "2026-12-01", "status": "EXPIRED"},
        ],
        "ledger": [
            {"ref": "LDG-7712", "time": "2026-12-01 00:02:08", "type": "DEBIT", "amount_inr": 499,
             "order_ref": "RENEW-44102", "note": "Auto-renewal DATA-BUNDLE-20GB"},
            {"ref": "LDG-7713", "time": "2026-12-01 00:02:09", "type": "NOTE", "amount_inr": 0,
             "order_ref": "RENEW-44102", "note": "New bucket not created: fault PROV-E17"},
        ],
        "provisioning": [
            {"time": "2026-12-01 00:02:09", "fault": "PROV-E17", "status": "FAILED",
             "detail": "Policy server timeout; bucket not created; no automatic retry"},
        ],
    },
    "98450-00103": {
        "name": "Priya Nair",
        "plan": "POST-ROAM-LITE",
        "bindings": {"ROAM-DATA": 2, "DATA": 1},
        "wallet_inr": 600,
        "buckets": [],
        "ledger": [
            {"ref": "LDG-8820", "time": "2026-12-09 14:21:44", "type": "DEBIT", "amount_inr": 750,
             "order_ref": "SES-9902-1", "note": "ROAM-DATA usage, 500 MB"},
        ],
        "provisioning": [],
    },
}

EVENTS = [
    {"session_id": "SES-7741-A", "msisdn": "98450-00101", "time": "2026-12-11 19:04:12", "service": "ADDON-5GB",
     "event": "CCR-I", "units": "1 pack", "charged_inr": 99, "result_code": 2001, "tariff_version": 1,
     "order_ref": "ORD-88213", "node_note": "Pack accepted. ADDON-5GB bucket created."},
    {"session_id": "SES-7741-B", "msisdn": "98450-00101", "time": "2026-12-11 19:04:15", "service": "ADDON-5GB",
     "event": "CCR-I", "units": "1 pack", "charged_inr": 99, "result_code": 2001, "tariff_version": 1,
     "order_ref": "ORD-88213",
     "node_note": "Same order reference as SES-7741-A, received 3 s later from the USSD channel "
                  "(channel retry). No bucket created, but charged again."},
    {"session_id": "SES-7742-1", "msisdn": "98450-00101", "time": "2026-12-11 20:10:05", "service": "DATA",
     "event": "CCR-U", "units": "310 MB", "charged_inr": 0, "result_code": 2001, "tariff_version": 1,
     "order_ref": None, "node_note": "Served from bucket DATA-10GB."},
    {"session_id": "SES-5520-1", "msisdn": "98450-00102", "time": "2026-12-10 08:12:31", "service": "DATA",
     "event": "CCR-I", "units": "0 MB", "charged_inr": 0, "result_code": 4012, "tariff_version": 1,
     "order_ref": None,
     "node_note": "DIAMETER_CREDIT_LIMIT_REACHED: no active data bucket and no wallet fallback on this plan."},
    {"session_id": "SES-5520-2", "msisdn": "98450-00102", "time": "2026-12-10 08:14:02", "service": "DATA",
     "event": "CCR-I", "units": "0 MB", "charged_inr": 0, "result_code": 4012, "tariff_version": 1,
     "order_ref": None,
     "node_note": "DIAMETER_CREDIT_LIMIT_REACHED: no active data bucket and no wallet fallback on this plan."},
    {"session_id": "SES-5531-1", "msisdn": "98450-00102", "time": "2026-12-11 09:40:18", "service": "DATA",
     "event": "CCR-I", "units": "0 MB", "charged_inr": 0, "result_code": 4012, "tariff_version": 1,
     "order_ref": None,
     "node_note": "DIAMETER_CREDIT_LIMIT_REACHED: no active data bucket and no wallet fallback on this plan."},
    {"session_id": "SES-9902-1", "msisdn": "98450-00103", "time": "2026-12-09 14:02:10", "service": "ROAM-DATA",
     "event": "CCR-T", "units": "500 MB", "charged_inr": 750, "result_code": 2001, "tariff_version": 2,
     "order_ref": "SES-9902-1",
     "node_note": "Final unit indication. Rated with the tariff version bound to this subscriber."},
]

FAULT_LOG = [
    {"fault": "PROV-E17", "date": "2026-12-01", "subscribers_affected": 340,
     "sample_msisdns": ["98450-00102", "98450-00117", "98450-00266"],
     "description": "Policy server timeout during bundle renewal. New bucket not created, no automatic retry."},
    {"fault": "PROV-E09", "date": "2026-11-20", "subscribers_affected": 12,
     "sample_msisdns": ["98450-00044"],
     "description": "Recharge notification not sent. Balance was correct."},
    {"fault": "ROAM-V3-ROLLOUT", "date": "2026-11-15", "subscribers_affected": 1,
     "sample_msisdns": ["98450-00103"],
     "description": "Roaming tariff v3 rollout skipped this subscriber's binding, which stayed on v2."},
]


def _find_event(session_id):
    for event in EVENTS:
        if event["session_id"] == session_id:
            return event
    return None


def _mb(units):
    if units.endswith("MB"):
        return int(units.split()[0])
    return 0


def _price(service, version, mb):
    tariff = TARIFFS.get((service, version))
    if tariff is None:
        return 0
    if "flat_inr" in tariff:
        return tariff["flat_inr"]
    return round(tariff["per_mb_inr"] * mb, 2)


@tool
def search_events(msisdn: str, days_back: int = 14) -> str:
    """List a subscriber's charging events (CCR/CCA) from the last N days, newest first.
    Use this first to see what the network actually did."""
    if msisdn not in SUBSCRIBERS:
        return "No subscriber " + msisdn + " found in charging."
    rows = []
    for event in EVENTS:
        if event["msisdn"] != msisdn:
            continue
        day = datetime.strptime(event["time"], "%Y-%m-%d %H:%M:%S").date()
        if (TODAY - day).days <= days_back:
            rows.append(event)
    if len(rows) == 0:
        return "No charging events for " + msisdn + " in the last " + str(days_back) + " days."
    rows.sort(key=lambda e: e["time"], reverse=True)
    lines = []
    for e in rows:
        lines.append(e["time"] + " | " + e["session_id"] + " | " + e["service"] + " " + e["event"]
                     + " | units " + e["units"] + " | charged Rs " + str(e["charged_inr"])
                     + " | result " + str(e["result_code"]))
    return "\n".join(lines)


@tool
def get_event(session_id: str) -> str:
    """Full detail of one charging event, including the note the charging node wrote on it."""
    event = _find_event(session_id)
    if event is None:
        return "No event " + session_id + "."
    return "\n".join([
        "session: " + event["session_id"],
        "time: " + event["time"],
        "service: " + event["service"] + " (" + event["event"] + ")",
        "units: " + event["units"],
        "charged: Rs " + str(event["charged_inr"]),
        "result code: " + str(event["result_code"]),
        "tariff version on event: v" + str(event["tariff_version"]),
        "order reference: " + str(event["order_ref"]),
        "node note: " + event["node_note"],
    ])


@tool
def get_balances(msisdn: str) -> str:
    """Current wallet balance and data buckets (allocated, used, expiry, status) for a subscriber."""
    sub = SUBSCRIBERS.get(msisdn)
    if sub is None:
        return "No subscriber " + msisdn + " found."
    lines = ["wallet: Rs " + str(sub["wallet_inr"])]
    if len(sub["buckets"]) == 0:
        lines.append("buckets: none")
    for b in sub["buckets"]:
        lines.append("bucket " + b["name"] + ": " + str(b["used_mb"]) + " of " + str(b["allocated_mb"])
                     + " MB used, expires " + b["expires"] + ", status " + b["status"])
    return "\n".join(lines)


@tool
def get_ledger(msisdn: str) -> str:
    """The wallet ledger for a subscriber: every debit, credit and note, with order references."""
    sub = SUBSCRIBERS.get(msisdn)
    if sub is None:
        return "No subscriber " + msisdn + " found."
    lines = []
    for entry in sub["ledger"]:
        lines.append(entry["ref"] + " | " + entry["time"] + " | " + entry["type"] + " Rs "
                     + str(entry["amount_inr"]) + " | order " + str(entry["order_ref"]) + " | " + entry["note"])
    for p in sub["provisioning"]:
        lines.append("provisioning " + p["time"] + " | " + p["fault"] + " | " + p["status"] + " | " + p["detail"])
    return "\n".join(lines) if lines else "Ledger is empty."


@tool
def find_affected_subscribers(fault_code: str) -> str:
    """Check how many subscribers a provisioning or rollout fault touched. Use it to tell a
    one-customer problem from a systemic one."""
    for item in FAULT_LOG:
        if item["fault"] == fault_code.strip().upper():
            return ("fault " + item["fault"] + " on " + item["date"] + ": " + str(item["subscribers_affected"])
                    + " subscribers affected. " + item["description"]
                    + " Sample: " + ", ".join(item["sample_msisdns"]))
    return "No fault " + fault_code + " in the log."


@tool
def get_subscription(msisdn: str) -> str:
    """The subscriber's plan and, for each service, the tariff version bound to them compared
    with the version that is active today."""
    sub = SUBSCRIBERS.get(msisdn)
    if sub is None:
        return "No subscriber " + msisdn + " found."
    lines = ["plan: " + sub["plan"]]
    for service, bound in sub["bindings"].items():
        active = ACTIVE_TARIFF_VERSION[service]
        status = "OK" if bound == active else "STALE (bound v" + str(bound) + ", active v" + str(active) + ")"
        lines.append("binding " + service + ": v" + str(bound) + " | " + status)
    return "\n".join(lines)


@tool
def rate_event(session_id: str) -> str:
    """Re-rate one charging event at today's active tariff and compare it with what was charged.
    Shows whether the customer was charged the right amount."""
    event = _find_event(session_id)
    if event is None:
        return "No event " + session_id + "."
    service = event["service"]
    bound = event["tariff_version"]
    active = ACTIVE_TARIFF_VERSION[service]
    mb = _mb(event["units"])
    actual = event["charged_inr"]
    lines = [
        session_id + " (" + service + ", " + event["units"] + "): actual charge Rs " + str(actual),
        "rated at the tariff version on this event (v" + str(bound) + "): Rs " + str(_price(service, bound, mb)),
        "rated at the active tariff version (v" + str(active) + "): Rs " + str(_price(service, active, mb)),
        "difference against the active tariff: Rs " + str(round(actual - _price(service, active, mb), 2)),
    ]
    if bound != active:
        lines.append("tariff version mismatch: event used v" + str(bound) + ", active is v" + str(active) + ".")
    return "\n".join(lines)
