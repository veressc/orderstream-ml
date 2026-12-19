"""Fit on past orders, select an operating point, and evaluate on future orders."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, batches

MISSED_DELAY_COST = 4
THRESHOLDS = tuple(i / 100 for i in range(5, 96, 5))


@dataclass(frozen=True)
class LogisticModel:
    """Portable JSON weights in original feature units. Never unpickle user data."""

    weights: list[float]
    bias: float

    @classmethod
    def export(cls, scaler, estimator):
        # Substitute z = (x - mean) / scale into logit = w @ z + b.
        weights = estimator.coef_[0] / scaler.scale_
        bias = estimator.intercept_[0] - weights @ scaler.mean_
        return cls(weights.tolist(), float(bias))

    def probability(self, x):
        logit = np.asarray(x) @ self.weights + self.bias
        return 1 / (1 + np.exp(-np.clip(logit, -50, 50)))


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def update(self, labels, warnings):
        positive = labels == 1
        self.tp += int(np.count_nonzero(positive & warnings))
        self.fp += int(np.count_nonzero(~positive & warnings))
        self.tn += int(np.count_nonzero(~positive & ~warnings))
        self.fn += int(np.count_nonzero(positive & ~warnings))

    @property
    def cost(self):
        return self.fp + MISSED_DELAY_COST * self.fn

    def summary(self):
        n = self.tp + self.fp + self.tn + self.fn
        return {
            "rows": n,
            "confusion": vars(self).copy(),
            "precision": round(self.tp / max(self.tp + self.fp, 1), 5),
            "recall": round(self.tp / max(self.tp + self.fn, 1), 5),
            "f1": round(2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1), 5),
            "cost_per_1000": round(1000 * self.cost / n, 3),
        }


def train(db, run, rows, seed):
    # Freeze scales before training. Each pass reads only training files.
    scaler = StandardScaler()
    for _, x, _ in batches(db, run, rows, "train"):
        scaler.partial_fit(x)
    estimator = SGDClassifier(
        loss="log_loss", learning_rate="constant", eta0=0.002, random_state=seed
    )
    for _, x, y in batches(db, run, rows, "train"):
        estimator.partial_fit(scaler.transform(x), y, classes=[0, 1])
    return LogisticModel.export(scaler, estimator), int(scaler.n_samples_seen_)


def choose_threshold(db, run, rows, model):
    grid = {t: Counts() for t in THRESHOLDS}
    for _, x, y in batches(db, run, rows, "validation"):
        scores = model.probability(x)
        for threshold, counts in grid.items():
            counts.update(y, scores >= threshold)
    # Prefer the quieter policy on ties.
    best = min(grid, key=lambda t: (grid[t].cost, -t))
    return best, grid[best].summary()


def evaluate(db, run, rows, model, threshold):
    classifier, baseline = Counts(), Counts()
    highest, lowest = (-1, None), (2, None)
    for ids, x, y in batches(db, run, rows, "test"):
        scores = model.probability(x)
        classifier.update(y, scores >= threshold)
        # A dispatcher flags every order with a 24-hour promise.
        baseline.update(y, x[:, FEATURES.index("promised_hours")] == 24)
        hi, lo = int(np.argmax(scores)), int(np.argmin(scores))
        if scores[hi] > highest[0]:
            highest = scores[hi], int(ids[hi])
        if scores[lo] < lowest[0]:
            lowest = scores[lo], int(ids[lo])
    return {"model": classifier.summary(), "baseline": baseline.summary()}, [
        highest[1],
        lowest[1],
    ]
