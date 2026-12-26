import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import data as data_mod
from app.drift import drift_report, ks_statistic, psi, severity
from app.model import LogisticModel, auc, calibration_error, evaluate, train_logistic
from app.registry import Registry
from app.service import PredictionService


def trained(rows=None):
    rows = rows or data_mod.generate(1200, seed=42)
    train, test = data_mod.split(rows)
    model = train_logistic(data_mod.feature_matrix(train),
                           [r.label for r in train], data_mod.FEATURES)
    model.metrics = evaluate(model.predict_proba(data_mod.feature_matrix(test)),
                             [r.label for r in test])
    return model, train, test


class TestData(unittest.TestCase):
    def test_generate_deterministic(self):
        a = data_mod.generate(50, seed=1)
        b = data_mod.generate(50, seed=1)
        self.assertEqual([r.features for r in a], [r.features for r in b])
        self.assertEqual([r.label for r in a], [r.label for r in b])

    def test_drift_shifts_means(self):
        base = data_mod.generate(2000, seed=5)
        drifted = data_mod.generate(2000, seed=5, drift=True)
        mean = lambda rows, n: sum(r.features[n] for r in rows) / len(rows)
        self.assertGreater(mean(drifted, "monthly_spend_inr"), mean(base, "monthly_spend_inr"))
        self.assertLess(mean(drifted, "login_days_30d"), mean(base, "login_days_30d"))
        self.assertGreater(mean(drifted, "support_tickets_90d"),
                           mean(base, "support_tickets_90d"))

    def test_validate_accepts_good_payload(self):
        payload = {name: 1.0 for name in data_mod.FEATURES}
        payload["feature_usage_ratio"] = 0.5
        self.assertEqual(data_mod.validate_features(payload)["tenure_months"], 1.0)

    def test_validate_rejects_missing_extra_and_bad_types(self):
        with self.assertRaises(ValueError):
            data_mod.validate_features({"tenure_months": 3})
        payload = {name: 1.0 for name in data_mod.FEATURES}
        payload["surprise"] = 1
        with self.assertRaises(ValueError):
            data_mod.validate_features(payload)
        payload = {name: 1.0 for name in data_mod.FEATURES}
        payload["tenure_months"] = True  # bool is not a number here
        with self.assertRaises(ValueError):
            data_mod.validate_features(payload)

    def test_validate_rejects_nan_inf_and_out_of_range(self):
        for bad in (math.nan, math.inf, -5, 10_000):
            payload = {name: 1.0 for name in data_mod.FEATURES}
            payload["feature_usage_ratio"] = 0.5
            payload["tenure_months"] = bad
            with self.assertRaises(ValueError, msg=str(bad)):
                data_mod.validate_features(payload)

    def test_split_is_disjoint_and_complete(self):
        rows = data_mod.generate(100, seed=3)
        train, test = data_mod.split(rows)
        self.assertEqual(len(train) + len(test), 100)
        self.assertEqual(len(test), 25)


class TestModel(unittest.TestCase):
    def test_learns_signal(self):
        model, _train, test = trained()
        metrics = evaluate(model.predict_proba(data_mod.feature_matrix(test)),
                           [r.label for r in test])
        self.assertGreater(metrics["auc"], 0.75)
        self.assertGreater(metrics["f1"], 0.5)

    def test_coefficient_signs_match_domain(self):
        model, _, _ = trained()
        coef = model.coefficients()
        self.assertLess(coef["tenure_months"], 0)       # longer tenure, less churn
        self.assertGreater(coef["support_tickets_90d"], 0)
        self.assertLess(coef["feature_usage_ratio"], 0)
        self.assertGreater(coef["payment_failures_90d"], 0)

    def test_probabilities_in_unit_interval(self):
        model, _, test = trained()
        for p in model.predict_proba(data_mod.feature_matrix(test)):
            self.assertTrue(0.0 < p < 1.0)

    def test_fingerprint_stable_and_sensitive(self):
        model, _, _ = trained()
        clone = LogisticModel.from_dict(model.to_dict())
        self.assertEqual(model.fingerprint(), clone.fingerprint())
        clone.weights[0] += 0.01
        self.assertNotEqual(model.fingerprint(), clone.fingerprint())

    def test_auc_perfect_and_reversed(self):
        self.assertEqual(auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertEqual(auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)
        self.assertEqual(auc([0.5, 0.5], [1, 0]), 0.5)

    def test_calibration_error_zero_when_perfect(self):
        scores = [0.0] * 50 + [1.0] * 50
        labels = [0] * 50 + [1] * 50
        self.assertAlmostEqual(calibration_error(scores, labels), 0.0)
        self.assertGreater(calibration_error([0.9] * 100, [0] * 100), 0.8)

    def test_evaluate_counts(self):
        m = evaluate([0.9, 0.6, 0.4, 0.1], [1, 0, 1, 0])
        self.assertEqual(m["accuracy"], 0.5)
        self.assertEqual(m["precision"], 0.5)
        self.assertEqual(m["recall"], 0.5)


class TestDrift(unittest.TestCase):
    def test_psi_near_zero_for_same_distribution(self):
        import random
        rng = random.Random(0)
        ref = [rng.gauss(0, 1) for _ in range(3000)]
        cur = [rng.gauss(0, 1) for _ in range(3000)]
        self.assertLess(psi(ref, cur), 0.05)

    def test_psi_large_for_shifted_distribution(self):
        import random
        rng = random.Random(0)
        ref = [rng.gauss(0, 1) for _ in range(3000)]
        cur = [rng.gauss(1.5, 1) for _ in range(3000)]
        self.assertGreater(psi(ref, cur), 0.25)

    def test_psi_constant_reference(self):
        self.assertEqual(psi([5.0] * 100, [5.0] * 100), 0.0)
        self.assertEqual(psi([5.0] * 100, [6.0] * 100), 1.0)

    def test_ks_bounds(self):
        self.assertEqual(ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertEqual(ks_statistic([1, 2, 3], [10, 11, 12]), 1.0)

    def test_severity_bands(self):
        self.assertEqual(severity(0.05), "stable")
        self.assertEqual(severity(0.15), "watch")
        self.assertEqual(severity(0.30), "drift")

    def test_report_flags_injected_drift_only(self):
        base = data_mod.generate(2000, seed=8)
        fresh = data_mod.generate(2000, seed=9)
        drifted = data_mod.generate(2000, seed=9, drift=True)
        ref = {n: data_mod.column(base, n) for n in data_mod.FEATURES}
        calm = drift_report(ref, {n: data_mod.column(fresh, n) for n in data_mod.FEATURES})
        storm = drift_report(ref, {n: data_mod.column(drifted, n)
                                   for n in data_mod.FEATURES})
        self.assertEqual(calm["overall"], "stable")
        self.assertEqual(storm["overall"], "drift")
        self.assertIn("monthly_spend_inr", storm["drifted_features"])
        self.assertNotIn("tenure_months", storm["drifted_features"])


class TestRegistryAndService(unittest.TestCase):
    def setUp(self):
        self.model, self.train, self.test = trained()
        self.registry = Registry()
        self.registry.register(self.model, note="champion")
        self.service = PredictionService(self.registry, self.train)

    def test_first_registered_is_champion(self):
        self.assertEqual(self.registry.champion()["version"], "v1")
        second, _, _ = trained(data_mod.generate(800, seed=77))
        entry = self.registry.register(second)
        self.assertEqual(entry["stage"], "challenger")

    def test_promotion_gate_rejects_weak_challenger(self):
        entry = {"version": "vX"}
        decision = self.registry.evaluate_promotion(
            entry,
            {"auc": 0.80, "f1": 0.60, "ece": 0.03},
            {"auc": 0.81, "f1": 0.61, "ece": 0.03})
        self.assertFalse(decision["promote"])

    def test_promotion_gate_rejects_miscalibrated(self):
        decision = self.registry.evaluate_promotion(
            {"version": "vX"},
            {"auc": 0.90, "f1": 0.70, "ece": 0.20},
            {"auc": 0.80, "f1": 0.61, "ece": 0.03})
        self.assertFalse(decision["promote"])
        self.assertTrue(any("ECE" in r for r in decision["reasons"]))

    def test_promotion_archives_old_champion(self):
        second, _, _ = trained(data_mod.generate(800, seed=77))
        entry = self.registry.register(second)
        decision = {"promote": True, "reasons": ["test"]}
        self.registry.promote(entry, decision)
        self.assertEqual(self.registry.champion()["version"], "v2")
        stages = {e["version"]: e["stage"] for e in self.registry.versions}
        self.assertEqual(stages["v1"], "archived")

    def test_registry_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "registry.json")
            self.registry.save(path)
            loaded = Registry.load(path)
            self.assertEqual(loaded.champion()["model"].fingerprint(),
                             self.model.fingerprint())
            with open(path) as fh:
                json.load(fh)  # valid JSON on disk

    def test_predict_shape_and_validation(self):
        result = self.service.predict(self.test[0].features)
        self.assertIn(result["risk_band"], ("low", "medium", "high"))
        self.assertEqual(result["model_version"], "v1")
        with self.assertRaises(ValueError):
            self.service.predict({"tenure_months": 3})

    def test_batch_limits(self):
        with self.assertRaises(ValueError):
            self.service.predict_batch([])
        with self.assertRaises(ValueError):
            self.service.predict_batch([self.test[0].features] * 1001)
        self.assertEqual(len(self.service.predict_batch(
            [r.features for r in self.test[:5]])), 5)

    def test_shadow_scoring_counts_disagreement(self):
        second, _, _ = trained(data_mod.generate(800, seed=77, drift=True))
        self.registry.register(second)
        for row in self.test[:50]:
            self.service.predict(row.features)
        health = self.service.health()
        self.assertEqual(health["shadow_compared"], 50)
        self.assertIsNotNone(health["shadow_disagreement_rate"])

    def test_retrain_gate_quiet_then_fires(self):
        fresh = data_mod.generate(1500, seed=321)
        self.assertFalse(self.service.retraining_decision(fresh)["retrain"])
        drifted = data_mod.generate(1500, seed=321, drift=True)
        decision = self.service.retraining_decision(drifted)
        self.assertTrue(decision["retrain"])
        self.assertTrue(decision["reasons"])


if __name__ == "__main__":
    unittest.main()
