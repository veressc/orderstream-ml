import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from orderstream.agent import inspect_order, verify_order
from orderstream.data import FEATURES, SHARD_SIZE, WINDOWS, connect, shards
from orderstream.model import Counts, LogisticModel, choose_threshold
from orderstream.pipeline import ARTIFACTS, demo, replay
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler


class Contracts(unittest.TestCase):
    def test_partition_coverage_and_bound_even_for_uneven_days(self):
        for rows in (2001, 1_000_000, 2_500_001):
            cursor = 1
            for _, _, start, stop in shards(rows):
                self.assertEqual(start, cursor)
                self.assertTrue(0 < stop - start <= SHARD_SIZE)
                cursor = stop
            self.assertEqual(cursor, rows + 1)

    def test_temporal_gap_covers_slowest_delivery(self):
        for left, right in [("train", "validation"), ("validation", "test")]:
            last_hour = max(WINDOWS[left]) * 24 + 23
            self.assertLess(last_hour + 96, min(WINDOWS[right]) * 24)

    def test_export_matches_sklearn(self):
        x = np.array([[3, 0], [1, 1], [4, 1], [0, 0]], dtype=float)
        scaler = StandardScaler().partial_fit(x)
        z = scaler.transform(x)
        estimator = SGDClassifier(loss="log_loss", random_state=5)
        estimator.partial_fit(z, [0, 1, 0, 1], classes=[0, 1])
        model = LogisticModel.export(scaler, estimator)
        np.testing.assert_allclose(model.probability(x), estimator.predict_proba(z)[:, 1])

    def test_confusion_accumulates_across_shards(self):
        counts = Counts()
        counts.update(np.array([1, 0]), np.array([True, True]))
        counts.update(np.array([1, 0]), np.array([False, False]))
        self.assertEqual(counts.cost, 5)
        self.assertEqual(counts.summary()["f1"], 0.5)
        self.assertEqual(counts.summary()["cost_per_1000"], 1250)

    def test_threshold_uses_validation_only_and_weights_misses(self):
        # A risk of 0.3 for both cases: one false alarm costs less than one miss.
        model = LogisticModel([0], -0.8)
        batch = [(None, np.zeros((2, 1)), np.array([0, 1]))]
        with patch("orderstream.model.batches", return_value=batch) as stream:
            threshold, result = choose_threshold(None, None, 2, model)
        stream.assert_called_once_with(None, None, 2, "validation")
        self.assertEqual(threshold, 0.30)
        self.assertEqual(result["confusion"]["fn"], 0)

    def test_invalid_inputs(self):
        for rows, seed in [(1999, 0), (2000, -1), (2000, 2**32)]:
            with self.assertRaises(ValueError):
                demo(rows, seed)
        self.assertFalse(verify_order({}))


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ARTIFACTS.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=ARTIFACTS)
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.rows = 10_000
        cls.report = demo(rows=cls.rows, root=cls.root)
        cls.snapshot = cls.root / cls.report["snapshot"]

    def test_raw_clean_and_rejected_counts_reconcile(self):
        q = self.report["quality"]
        self.assertEqual(q["raw_events"], 10_200)
        self.assertEqual(q["duplicate_events"], 200)
        self.assertEqual(q["invalid_orders"], 10_000 // 97 + 10_000 // 113)
        self.assertEqual(q["clean_orders"], self.rows - q["invalid_orders"])
        included = (
            self.report["train_rows"]
            + self.report["validation"]["rows"]
            + self.report["test"]["model"]["rows"]
        )
        self.assertEqual(q["clean_orders"], included + q["gap_orders"])
        with connect(self.snapshot) as db:
            kept, unique = db.execute(
                "SELECT count(*), count(DISTINCT order_id) FROM read_parquet(?)",
                [str(self.snapshot / "clean" / "*.parquet")],
            ).fetchall()[0]
        self.assertEqual(kept, q["clean_orders"])
        self.assertEqual(kept, unique)

    def test_json_and_fresh_snapshot_reproduce_results(self):
        self.assertEqual(json.loads((self.root / "metrics.json").read_text()), self.report)
        other = demo(rows=self.rows, root=self.root / "second")
        self.assertNotEqual(other["snapshot"], self.report["snapshot"])
        for key in ("quality", "model", "threshold", "test", "agent_examples"):
            self.assertEqual(other[key], self.report[key])

    def test_review_is_dry_and_has_only_checkout_facts(self):
        review, monitor = self.report["agent_examples"]
        self.assertEqual(review["action"], "review")
        self.assertFalse(review["draft"]["sent"])
        self.assertTrue(review["dry_run"])
        self.assertEqual(set(review["draft"]["facts"]), set(FEATURES))
        self.assertTrue({"delivered_at", "late", "order_id"}.isdisjoint(FEATURES))
        self.assertEqual(monitor["action"], "monitor")
        self.assertNotIn("draft", monitor)
        self.assertEqual(replay(review["order_id"], self.root), review)

    def test_missing_rejected_and_old_orders_abstain(self):
        for order_id in (1, 97 * 100, self.rows + 1):
            result = replay(order_id, self.root)
            self.assertEqual(result["action"], "abstain")
            self.assertEqual(result["tools"], ["lookup_order"])
            self.assertNotIn("risk", result)

    def test_invalid_feature_blocks_scoring(self):
        facts = self.report["agent_examples"][0]["draft"]["facts"]
        with patch("orderstream.agent.lookup_order", return_value={**facts, "distance_km": -1}):
            result = inspect_order(None, None, self.report, 9000)
        self.assertEqual(result["action"], "abstain")
        self.assertNotIn("score_risk", result["tools"])

    def test_schema_or_id_mismatch_fails_before_lookup(self):
        with self.assertRaises(ValueError):
            inspect_order(None, None, {**self.report, "features": ["late"]}, 1)
        with self.assertRaises(ValueError):
            inspect_order(None, None, self.report, "9000")


if __name__ == "__main__":
    unittest.main()
