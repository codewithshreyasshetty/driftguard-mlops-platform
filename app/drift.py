"""Data and prediction drift detection: PSI + Kolmogorov-Smirnov.

PSI (Population Stability Index) bins the reference population into
deciles and compares the current population against those fixed bins:
  PSI < 0.10  stable
  0.10-0.25   watch
  PSI >= 0.25 drift (retraining territory)
KS is the max gap between the two empirical CDFs, a bin-free cross-check.
"""
from __future__ import annotations

import math

PSI_WATCH = 0.10
PSI_DRIFT = 0.25


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("empty sample")
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def psi(reference: list[float], current: list[float], bins: int = 10) -> float:
    if not reference or not current:
        raise ValueError("PSI needs non-empty reference and current samples")
    ref_sorted = sorted(reference)
    if ref_sorted[0] == ref_sorted[-1]:  # constant reference
        return 0.0 if all(v == ref_sorted[0] for v in current) else 1.0
    edges = sorted({_quantile(ref_sorted, i / bins) for i in range(1, bins)})

    def proportions(values):
        counts = [0] * (len(edges) + 1)
        for v in values:
            idx = 0
            while idx < len(edges) and v > edges[idx]:
                idx += 1
            counts[idx] += 1
        # Laplace-style smoothing so empty bins do not explode the log term.
        return [(c + 0.5) / (len(values) + 0.5 * len(counts)) for c in counts]

    ref_p = proportions(reference)
    cur_p = proportions(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_p, cur_p))


def ks_statistic(a: list[float], b: list[float]) -> float:
    if not a or not b:
        raise ValueError("KS needs non-empty samples")
    a_sorted, b_sorted = sorted(a), sorted(b)
    i = j = 0
    max_gap = 0.0
    for value in sorted(set(a_sorted) | set(b_sorted)):
        while i < len(a_sorted) and a_sorted[i] <= value:
            i += 1
        while j < len(b_sorted) and b_sorted[j] <= value:
            j += 1
        max_gap = max(max_gap, abs(i / len(a_sorted) - j / len(b_sorted)))
    return max_gap


def severity(psi_value: float) -> str:
    if psi_value >= PSI_DRIFT:
        return "drift"
    if psi_value >= PSI_WATCH:
        return "watch"
    return "stable"


def drift_report(reference: dict, current: dict) -> dict:
    """reference/current: {feature_name: [values]}. Returns per-feature
    PSI/KS/severity plus the overall verdict."""
    features = {}
    for name in sorted(reference):
        if name not in current:
            raise ValueError(f"current window missing feature {name}")
        p = psi(reference[name], current[name])
        features[name] = {
            "psi": round(p, 4),
            "ks": round(ks_statistic(reference[name], current[name]), 4),
            "severity": severity(p),
            "reference_mean": round(sum(reference[name]) / len(reference[name]), 4),
            "current_mean": round(sum(current[name]) / len(current[name]), 4),
        }
    drifted = [n for n, f in features.items() if f["severity"] == "drift"]
    watching = [n for n, f in features.items() if f["severity"] == "watch"]
    overall = "drift" if drifted else "watch" if watching else "stable"
    return {
        "features": features,
        "drifted_features": drifted,
        "watch_features": watching,
        "overall": overall,
        "max_psi": max((f["psi"] for f in features.values()), default=0.0),
    }
