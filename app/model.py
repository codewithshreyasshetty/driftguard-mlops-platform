"""Logistic regression from scratch + honest evaluation metrics.

No ML library: standardisation, batch gradient descent with L2, and every
metric (AUC, log-loss, Brier, calibration error) implemented directly so
the numbers in the README can be traced to code.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class LogisticModel:
    feature_names: list
    means: list
    stds: list
    weights: list
    bias: float
    metrics: dict = field(default_factory=dict)
    trained_on: int = 0

    def predict_proba_one(self, values: list[float]) -> float:
        z = self.bias
        for value, mean, std, weight in zip(values, self.means, self.stds, self.weights):
            z += weight * ((value - mean) / std)
        return _sigmoid(z)

    def predict_proba(self, matrix: list[list[float]]) -> list[float]:
        return [self.predict_proba_one(row) for row in matrix]

    def fingerprint(self) -> str:
        """Stable identity of the exact model artefact (weights + scaling)."""
        payload = json.dumps(
            {
                "features": self.feature_names,
                "means": [round(v, 10) for v in self.means],
                "stds": [round(v, 10) for v in self.stds],
                "weights": [round(v, 10) for v in self.weights],
                "bias": round(self.bias, 10),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def coefficients(self) -> dict:
        """Standardised weights: comparable effect sizes, used for explanation."""
        return {name: round(w, 4) for name, w in zip(self.feature_names, self.weights)}

    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "means": self.means,
            "stds": self.stds,
            "weights": self.weights,
            "bias": self.bias,
            "metrics": self.metrics,
            "trained_on": self.trained_on,
            "fingerprint": self.fingerprint(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LogisticModel":
        return cls(
            feature_names=list(data["feature_names"]),
            means=list(data["means"]),
            stds=list(data["stds"]),
            weights=list(data["weights"]),
            bias=float(data["bias"]),
            metrics=dict(data.get("metrics", {})),
            trained_on=int(data.get("trained_on", 0)),
        )


def train_logistic(matrix, labels, feature_names, epochs=800, lr=0.1, l2=0.001):
    if not matrix or len(matrix) != len(labels):
        raise ValueError("matrix and labels must be non-empty and equal length")
    n, d = len(matrix), len(feature_names)
    means = [sum(row[j] for row in matrix) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in matrix) / n
        stds.append(math.sqrt(var) or 1.0)  # constant feature: scale by 1
    scaled = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in matrix]

    weights = [0.0] * d
    bias = 0.0
    for _ in range(epochs):
        grad_w = [0.0] * d
        grad_b = 0.0
        for row, y in zip(scaled, labels):
            err = _sigmoid(bias + sum(w * x for w, x in zip(weights, row))) - y
            for j in range(d):
                grad_w[j] += err * row[j]
            grad_b += err
        for j in range(d):
            weights[j] -= lr * (grad_w[j] / n + l2 * weights[j])
        bias -= lr * (grad_b / n)

    model = LogisticModel(list(feature_names), means, stds, weights, bias, trained_on=n)
    model.metrics = evaluate(model.predict_proba(matrix), labels)
    return model


def auc(scores: list[float], labels: list[int]) -> float:
    """Rank AUC (Mann-Whitney), ties count half."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        raise ValueError("AUC needs both classes present")
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos) * len(neg))


def evaluate(scores: list[float], labels: list[int], threshold: float = 0.5) -> dict:
    if not scores or len(scores) != len(labels):
        raise ValueError("scores and labels must be non-empty and equal length")
    tp = sum(1 for s, y in zip(scores, labels) if s >= threshold and y == 1)
    fp = sum(1 for s, y in zip(scores, labels) if s >= threshold and y == 0)
    fn = sum(1 for s, y in zip(scores, labels) if s < threshold and y == 1)
    tn = sum(1 for s, y in zip(scores, labels) if s < threshold and y == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    eps = 1e-12
    log_loss = -sum(
        y * math.log(max(s, eps)) + (1 - y) * math.log(max(1 - s, eps))
        for s, y in zip(scores, labels)
    ) / len(labels)
    brier = sum((s - y) ** 2 for s, y in zip(scores, labels)) / len(labels)
    return {
        "auc": round(auc(scores, labels), 4),
        "accuracy": round((tp + tn) / len(labels), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "log_loss": round(log_loss, 4),
        "brier": round(brier, 4),
        "ece": round(calibration_error(scores, labels), 4),
        "positive_rate": round(sum(labels) / len(labels), 4),
        "n": len(labels),
    }


def calibration_error(scores: list[float], labels: list[int], bins: int = 10) -> float:
    """Expected calibration error: |mean score - observed rate| per bin,
    weighted by bin size. A model can rank well (AUC) and still lie about
    probabilities; ECE catches that."""
    total = len(scores)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        members = [(s, y) for s, y in zip(scores, labels)
                   if lo <= s < hi or (b == bins - 1 and s == 1.0)]
        if not members:
            continue
        mean_score = sum(s for s, _ in members) / len(members)
        observed = sum(y for _, y in members) / len(members)
        ece += (len(members) / total) * abs(mean_score - observed)
    return ece
