"""Publish a small report only after the new snapshot is complete."""

import json
import re
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .agent import inspect_order
from .data import FEATURES, build_lake, connect
from .model import MISSED_DELAY_COST, choose_threshold, evaluate, train

ARTIFACTS = Path("artifacts")


def demo(rows=100_000, seed=42, root=ARTIFACTS):
    if rows < 2_000 or not 0 <= seed < 2**32:
        raise ValueError("Use at least 2000 orders and a seed between 0 and 4294967295.")
    run = root / f"run-{uuid4().hex}"
    run.mkdir(parents=True)
    with connect(run) as db:
        quality = build_lake(db, run, rows, seed)
        model, train_rows = train(db, run, rows, seed)
        threshold, validation = choose_threshold(db, run, rows, model)
        test, example_ids = evaluate(db, run, rows, model, threshold)
        report = {
            "snapshot": run.name,
            "source": "synthetic",
            "seed": seed,
            "requested_orders": rows,
            "quality": quality,
            "features": list(FEATURES),
            "model": asdict(model),
            "train_rows": train_rows,
            "missed_delay_cost": MISSED_DELAY_COST,
            "threshold": threshold,
            "validation": validation,
            "baseline_rule": "promised_hours == 24",
            "test": test,
        }
        report["agent_examples"] = [inspect_order(db, run, report, i) for i in example_ids]
    saved = run / "metrics.json"
    saved.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    saved.replace(root / "metrics.json")
    return report


def replay(order_id, root=ARTIFACTS):
    path = root / "metrics.json"
    if not path.is_file():
        raise ValueError("No report found. Run 'python -m orderstream demo' first.")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not re.fullmatch(r"run-[0-9a-f]{32}", report["snapshot"]):
        raise ValueError("Invalid snapshot name.")
    run = root / report["snapshot"]
    if not (run / "clean").is_dir():
        raise ValueError("Snapshot missing. Run the demo again.")
    with connect(run) as db:
        return inspect_order(db, run, report, order_id)
