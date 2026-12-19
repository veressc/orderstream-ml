"""A bounded decision agent. No network, free-form SQL, writes, or delivery promises."""

from .data import FEATURE_LIST, FEATURES, WINDOWS, shards
from .model import LogisticModel


def lookup_order(db, run, rows, order_id):
    """Replay test checkouts. Do not select or reveal the outcome column."""
    for _, name, start, stop in shards(rows, WINDOWS["test"]):
        if start <= order_id < stop:
            result = db.execute(
                f"SELECT {FEATURE_LIST} FROM read_parquet(?) WHERE order_id = ? LIMIT 2",
                [str(run / "clean" / name), order_id],
            ).fetchall()
            return dict(zip(FEATURES, result[0], strict=True)) if len(result) == 1 else None
    return None


def verify_order(order):
    return (
        all(type(order.get(name)) is int for name in FEATURES)
        and 1 <= order["distance_km"] <= 600
        and 0 <= order["backlog_hours"] <= 14
        and 1 <= order["items"] <= 8
        and order["promised_hours"] in {24, 48, 72}
        and order["evening"] in {0, 1}
        and order["weekend"] in {0, 1}
    )


def draft_handoff(order_id, order):
    return {
        "queue": "dispatch_manager",
        "order_id": order_id,
        "reason": "Predicted risk meets the review threshold. Check carrier capacity.",
        "facts": order,
        "sent": False,
    }


def inspect_order(db, run, report, order_id):
    """Choose one of three outcomes using an allowlist of tools and a learned score."""
    if report["features"] != list(FEATURES):
        raise ValueError("Feature schema mismatch. Run the demo again.")
    if type(order_id) is not int or order_id < 1:
        raise ValueError("Order ID must be a positive integer.")
    trace = ["lookup_order"]
    response = {"order_id": order_id, "dry_run": True, "tools": trace}
    order = lookup_order(db, run, report["requested_orders"], order_id)
    if order is None:
        return {
            **response,
            "action": "abstain",
            "reason": "No unique eligible test order.",
        }
    trace.append("verify_order")
    if not verify_order(order):
        return {**response, "action": "abstain", "reason": "Invalid order details."}
    trace.append("score_risk")
    model = LogisticModel(**report["model"])
    risk = float(model.probability([order[f] for f in FEATURES]))
    response.update(risk=round(risk, 6), threshold=report["threshold"])
    if risk < report["threshold"]:
        return {**response, "action": "monitor"}
    trace.append("draft_handoff")
    return {**response, "action": "review", "draft": draft_handoff(order_id, order)}
