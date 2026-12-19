"""Land replayable Parquet events, then clean one bounded shard at a time."""

from pathlib import Path

import duckdb
import numpy as np

SQL = Path(__file__).with_name("sql")
FEATURES = (
    "distance_km",
    "backlog_hours",
    "items",
    "promised_hours",
    "evening",
    "weekend",
)
FEATURE_LIST = ", ".join(FEATURES)
DAYS = 40
SHARD_SIZE = 25_000
WINDOWS = {"train": range(22), "validation": range(26, 31), "test": range(35, 40)}


def connect(run):
    db = duckdb.connect(config={"threads": 1, "memory_limit": "128MB"})
    db.execute("SET temp_directory = ?", [str(run / "spill")])
    return db


def shards(rows, days=range(DAYS)):
    """Return filename and half-open order ID interval for each shard."""
    for day in days:
        first = day * rows // DAYS + 1
        end = (day + 1) * rows // DAYS + 1
        for index, start in enumerate(range(first, end, SHARD_SIZE)):
            yield (
                day,
                f"d{day + 1:02d}-{index:04d}.parquet",
                start,
                min(start + SHARD_SIZE, end),
            )


def build_lake(db, run, rows, seed):
    raw, clean = run / "raw", run / "clean"
    raw.mkdir()
    clean.mkdir()
    generate = (SQL / "generate.sql").read_text(encoding="utf-8")
    transform = (SQL / "clean.sql").read_text(encoding="utf-8")
    counts = {
        "raw_events": 0,
        "duplicate_events": 0,
        "invalid_orders": 0,
        "clean_orders": 0,
        "gap_orders": 0,
        "shards": 0,
    }
    for day, name, start, stop in shards(rows):
        parameters = {"day": day, "start": start, "stop": stop, "seed": seed}
        db.sql(generate, params=parameters).write_parquet(str(raw / name), compression="zstd")
        db.read_parquet(str(raw / name)).create_view("events", replace=True)
        total, unique = db.execute(
            "SELECT count(*), count(DISTINCT order_id) FROM events"
        ).fetchall()[0]
        db.sql(transform).write_parquet(str(clean / name), compression="zstd")
        kept = db.read_parquet(str(clean / name)).count("*").fetchall()[0][0]
        counts["shards"] += 1
        counts["raw_events"] += total
        counts["duplicate_events"] += total - unique
        counts["invalid_orders"] += unique - kept
        counts["clean_orders"] += kept
        if not any(day in days for days in WINDOWS.values()):
            counts["gap_orders"] += kept
    return counts


def batches(db, run, rows, split):
    """No global sort, concatenation, DataFrame, or in-memory list of shards."""
    for _, name, _, _ in shards(rows, WINDOWS[split]):
        data = db.execute(
            f"SELECT order_id, {FEATURE_LIST}, late FROM read_parquet(?) ORDER BY order_id",
            [str(run / "clean" / name)],
        ).fetchnumpy()
        if len(data["late"]):
            x = np.column_stack([data[f] for f in FEATURES]).astype(np.float64)
            yield data["order_id"], x, data["late"]
