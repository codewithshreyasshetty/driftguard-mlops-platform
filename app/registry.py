"""Model registry with a champion/challenger promotion gate.

A challenger is never promoted on vibes: it must beat the champion's AUC
by a margin, not regress F1 beyond a tolerance, and stay calibrated.
Every decision (promote or reject) is recorded with its reasons.
"""
from __future__ import annotations

import json
import os
import tempfile
import time

PROMOTION_AUC_MARGIN = 0.005
PROMOTION_F1_TOLERANCE = 0.01
PROMOTION_MAX_ECE = 0.08


class Registry:
    def __init__(self):
        self.versions = []  # [{version, stage, model, registered_at, note}]
        self.audit = []

    def _log(self, action, detail):
        self.audit.append({"at": time.time(), "action": action, "detail": detail})

    def register(self, model, note: str = "") -> dict:
        version = f"v{len(self.versions) + 1}"
        stage = "champion" if self.champion() is None else "challenger"
        entry = {
            "version": version,
            "stage": stage,
            "model": model,
            "registered_at": time.time(),
            "note": note,
        }
        self.versions.append(entry)
        self._log("register", f"{version} as {stage} ({note}) fp={model.fingerprint()}")
        return entry

    def champion(self):
        for entry in reversed(self.versions):
            if entry["stage"] == "champion":
                return entry
        return None

    def latest_challenger(self):
        for entry in reversed(self.versions):
            if entry["stage"] == "challenger":
                return entry
        return None

    def evaluate_promotion(self, challenger_entry, challenger_metrics: dict,
                           champion_metrics: dict) -> dict:
        """Pure gate decision; does not mutate stages."""
        reasons = []
        auc_gain = challenger_metrics["auc"] - champion_metrics["auc"]
        if auc_gain < PROMOTION_AUC_MARGIN:
            reasons.append(
                f"AUC gain {auc_gain:+.4f} below required +{PROMOTION_AUC_MARGIN}")
        f1_delta = challenger_metrics["f1"] - champion_metrics["f1"]
        if f1_delta < -PROMOTION_F1_TOLERANCE:
            reasons.append(f"F1 regressed {f1_delta:+.4f} beyond tolerance")
        if challenger_metrics["ece"] > PROMOTION_MAX_ECE:
            reasons.append(
                f"ECE {challenger_metrics['ece']} above {PROMOTION_MAX_ECE} (miscalibrated)")
        return {
            "version": challenger_entry["version"],
            "promote": not reasons,
            "reasons": reasons or ["passes AUC margin, F1 tolerance and calibration cap"],
            "auc_gain": round(auc_gain, 4),
            "f1_delta": round(f1_delta, 4),
        }

    def promote(self, challenger_entry, decision: dict) -> dict:
        if not decision["promote"]:
            self._log("promotion_rejected",
                      f"{challenger_entry['version']}: {'; '.join(decision['reasons'])}")
            return decision
        old = self.champion()
        if old is not None:
            old["stage"] = "archived"
        challenger_entry["stage"] = "champion"
        self._log("promoted",
                  f"{challenger_entry['version']} replaces "
                  f"{old['version'] if old else 'none'}")
        return decision

    def summary(self) -> list:
        return [
            {
                "version": e["version"],
                "stage": e["stage"],
                "fingerprint": e["model"].fingerprint(),
                "trained_on": e["model"].trained_on,
                "metrics": e["model"].metrics,
                "note": e["note"],
            }
            for e in self.versions
        ]

    def save(self, path: str) -> None:
        from .model import LogisticModel  # noqa: F401  (kept for symmetry)

        payload = {
            "versions": [
                {**{k: v for k, v in e.items() if k != "model"},
                 "model": e["model"].to_dict()}
                for e in self.versions
            ],
            "audit": self.audit,
        }
        directory = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, path)  # atomic: a crash never leaves half a registry
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @classmethod
    def load(cls, path: str) -> "Registry":
        from .model import LogisticModel

        with open(path) as fh:
            payload = json.load(fh)
        registry = cls()
        for entry in payload["versions"]:
            entry = dict(entry)
            entry["model"] = LogisticModel.from_dict(entry["model"])
            registry.versions.append(entry)
        registry.audit = payload.get("audit", [])
        return registry
