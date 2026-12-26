"""Synthetic data generation and feature validation.

All data is synthetic and generated from a known process, so drift can be
injected on purpose and the detector's behaviour measured against ground
truth instead of guessed.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

FEATURES = [
    "tenure_months",
    "monthly_spend_inr",
    "support_tickets_90d",
    "login_days_30d",
    "feature_usage_ratio",
    "payment_failures_90d",
]

# Inclusive valid ranges enforced at serving time (server-side, always).
FEATURE_RANGES = {
    "tenure_months": (0.0, 120.0),
    "monthly_spend_inr": (0.0, 100_000.0),
    "support_tickets_90d": (0.0, 50.0),
    "login_days_30d": (0.0, 30.0),
    "feature_usage_ratio": (0.0, 1.0),
    "payment_failures_90d": (0.0, 20.0),
}


@dataclass(frozen=True)
class Row:
    features: dict
    label: int  # 1 = churned


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _true_churn_probability(f: dict, drift: bool = False) -> float:
    if not drift:
        logit = (
            1.1
            - 0.05 * f["tenure_months"]
            + 0.0005 * f["monthly_spend_inr"]
            + 0.40 * f["support_tickets_90d"]
            - 0.10 * f["login_days_30d"]
            - 2.3 * f["feature_usage_ratio"]
            + 0.65 * f["payment_failures_90d"]
        )
    else:
        # Concept drift: after the price hike the *relationship* changes,
        # not just the population. Loyalty (tenure) stops protecting,
        # spend sensitivity roughly doubles, and payment failures become
        # the strongest signal. A champion trained on the old world is
        # now genuinely wrong, which is what the promotion gate must catch.
        logit = (
            -4.2
            - 0.012 * f["tenure_months"]
            + 0.0011 * f["monthly_spend_inr"]
            + 0.55 * f["support_tickets_90d"]
            - 0.035 * f["login_days_30d"]
            - 0.7 * f["feature_usage_ratio"]
            + 0.95 * f["payment_failures_90d"]
        )
    return 1.0 / (1.0 + math.exp(-logit))


def generate(n: int, seed: int = 42, drift: bool = False) -> list[Row]:
    """Generate n synthetic customers.

    drift=True simulates a post-price-hike world: spend jumps, support
    tickets rise, logins and feature usage fall, payment failures rise
    (covariate drift), and the churn relationship itself changes
    (concept drift, see _true_churn_probability).
    """
    rng = random.Random(seed)
    rows: list[Row] = []
    for _ in range(n):
        f = {
            "tenure_months": _clip(rng.gauss(24, 14), 1, 72),
            "monthly_spend_inr": _clip(rng.gauss(1500, 800), 199, 6000),
            "support_tickets_90d": float(_clip(round(rng.gauss(2, 1.6)), 0, 10)),
            "login_days_30d": _clip(rng.gauss(15, 6), 0, 30),
            "feature_usage_ratio": _clip(rng.gauss(0.5, 0.2), 0.02, 0.98),
            "payment_failures_90d": float(_clip(round(rng.gauss(0.5, 0.9)), 0, 5)),
        }
        if drift:
            f["monthly_spend_inr"] = _clip(f["monthly_spend_inr"] * 1.45, 199, 9000)
            f["support_tickets_90d"] = _clip(f["support_tickets_90d"] + 2, 0, 12)
            f["login_days_30d"] = _clip(f["login_days_30d"] - 6, 0, 30)
            f["feature_usage_ratio"] = _clip(f["feature_usage_ratio"] - 0.2, 0.01, 0.98)
            f["payment_failures_90d"] = _clip(f["payment_failures_90d"] + 1, 0, 6)
        label = 1 if rng.random() < _true_churn_probability(f, drift=drift) else 0
        rows.append(Row(features=f, label=label))
    return rows


def validate_features(payload) -> dict:
    """Validate one serving payload. Returns clean float dict or raises
    ValueError naming every problem (missing, extra, non-numeric, NaN/inf,
    out of range). Booleans are rejected even though bool is an int."""
    if not isinstance(payload, dict):
        raise ValueError("features must be a JSON object")
    problems = []
    missing = [name for name in FEATURES if name not in payload]
    extra = [name for name in payload if name not in FEATURES]
    if missing:
        problems.append(f"missing features: {', '.join(missing)}")
    if extra:
        problems.append(f"unknown features: {', '.join(sorted(extra))}")
    clean = {}
    for name in FEATURES:
        if name not in payload:
            continue
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{name} must be a number")
            continue
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            problems.append(f"{name} must be finite")
            continue
        low, high = FEATURE_RANGES[name]
        if not low <= value <= high:
            problems.append(f"{name}={value} outside [{low}, {high}]")
            continue
        clean[name] = value
    if problems:
        raise ValueError("; ".join(problems))
    return clean


def split(rows: list[Row], seed: int = 7, test_ratio: float = 0.25):
    """Deterministic shuffled train/test split."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = int(len(rows) * (1 - test_ratio))
    train = [rows[i] for i in idx[:cut]]
    test = [rows[i] for i in idx[cut:]]
    return train, test


def feature_matrix(rows: list[Row]) -> list[list[float]]:
    return [[row.features[name] for name in FEATURES] for row in rows]


def column(rows: list[Row], name: str) -> list[float]:
    return [row.features[name] for row in rows]
