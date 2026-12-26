"""Serving layer: validated prediction, shadow scoring, drift checks and
the retraining gate that ties monitoring to action."""
from __future__ import annotations

import time
from collections import deque

from . import data as data_mod
from .drift import PSI_DRIFT, drift_report, psi, severity
from .model import evaluate

RETRAIN_AUC_DROP = 0.05
RETRAIN_MAX_ECE = 0.10


class PredictionService:
    def __init__(self, registry, reference_rows):
        self.registry = registry
        self.reference = {
            name: data_mod.column(reference_rows, name) for name in data_mod.FEATURES
        }
        champ = registry.champion()
        if champ is None:
            raise ValueError("registry has no champion to serve")
        self.reference_scores = champ["model"].predict_proba(
            data_mod.feature_matrix(reference_rows))
        self.served = 0
        self.latencies_ms = deque(maxlen=1000)
        self.shadow_compared = 0
        self.shadow_disagreements = 0
        self.audit = []

    def predict(self, payload) -> dict:
        """One validated prediction from the champion. If a challenger is
        registered it shadow-scores the same input (never returned to the
        caller) so disagreement can be measured before any promotion."""
        features = data_mod.validate_features(payload)
        values = [features[name] for name in data_mod.FEATURES]
        champ = self.registry.champion()
        start = time.perf_counter()
        score = champ["model"].predict_proba_one(values)
        challenger = self.registry.latest_challenger()
        if challenger is not None:
            shadow = challenger["model"].predict_proba_one(values)
            self.shadow_compared += 1
            if (shadow >= 0.5) != (score >= 0.5):
                self.shadow_disagreements += 1
        self.latencies_ms.append((time.perf_counter() - start) * 1000)
        self.served += 1
        return {
            "churn_probability": round(score, 4),
            "risk_band": "high" if score >= 0.7 else "medium" if score >= 0.4 else "low",
            "model_version": champ["version"],
            "model_fingerprint": champ["model"].fingerprint(),
        }

    def predict_batch(self, payloads: list) -> list:
        if not isinstance(payloads, list) or not payloads:
            raise ValueError("batch must be a non-empty list")
        if len(payloads) > 1000:
            raise ValueError("batch limited to 1000 rows")
        return [self.predict(p) for p in payloads]

    def check_drift(self, current_rows) -> dict:
        current = {
            name: data_mod.column(current_rows, name) for name in data_mod.FEATURES
        }
        report = drift_report(self.reference, current)
        champ = self.registry.champion()
        current_scores = champ["model"].predict_proba(
            data_mod.feature_matrix(current_rows))
        score_psi = psi(self.reference_scores, current_scores)
        report["prediction_drift"] = {
            "psi": round(score_psi, 4),
            "severity": severity(score_psi),
            "reference_mean_score": round(
                sum(self.reference_scores) / len(self.reference_scores), 4),
            "current_mean_score": round(sum(current_scores) / len(current_scores), 4),
        }
        return report

    def retraining_decision(self, current_rows, labelled: bool = True) -> dict:
        """Decide, with reasons, whether to retrain. Triggers: any feature
        in drift, two or more in watch, prediction drift, or (when labels
        are available) AUC drop / calibration blow-out vs the champion's
        validation metrics."""
        report = self.check_drift(current_rows)
        reasons = []
        if report["drifted_features"]:
            reasons.append(
                f"feature drift (PSI>={PSI_DRIFT}): {', '.join(report['drifted_features'])}")
        if len(report["watch_features"]) >= 2:
            reasons.append(
                f"{len(report['watch_features'])} features in watch band: "
                f"{', '.join(report['watch_features'])}")
        if report["prediction_drift"]["severity"] == "drift":
            reasons.append(
                f"prediction drift PSI={report['prediction_drift']['psi']}")
        performance = None
        if labelled:
            champ = self.registry.champion()
            scores = champ["model"].predict_proba(data_mod.feature_matrix(current_rows))
            performance = evaluate(scores, [r.label for r in current_rows])
            baseline_auc = champ["model"].metrics.get("auc")
            if baseline_auc is not None and baseline_auc - performance["auc"] >= RETRAIN_AUC_DROP:
                reasons.append(
                    f"AUC dropped {baseline_auc} -> {performance['auc']}")
            if performance["ece"] > RETRAIN_MAX_ECE:
                reasons.append(f"calibration ECE {performance['ece']} > {RETRAIN_MAX_ECE}")
        decision = {
            "retrain": bool(reasons),
            "reasons": reasons or ["no drift or performance trigger fired"],
            "drift": report,
            "current_performance": performance,
        }
        self.audit.append({"action": "retraining_decision",
                           "retrain": decision["retrain"], "reasons": reasons})
        return decision

    def health(self) -> dict:
        champ = self.registry.champion()
        lat = sorted(self.latencies_ms)
        p95 = lat[int(0.95 * (len(lat) - 1))] if lat else 0.0
        return {
            "status": "ok",
            "serving_version": champ["version"] if champ else None,
            "served": self.served,
            "p95_latency_ms": round(p95, 3),
            "shadow_compared": self.shadow_compared,
            "shadow_disagreement_rate": round(
                self.shadow_disagreements / self.shadow_compared, 4)
            if self.shadow_compared else None,
        }
