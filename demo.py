"""End-to-end DriftGuard lifecycle demo on synthetic data.

1. Train champion on the old world, evaluate on held-out old-world data.
2. Serve it; check a fresh same-world window -> no drift, no retrain.
3. Inject drift (price-hike world) -> drift report fires, retrain gate opens.
4. Train a challenger on drifted data, shadow-score, run promotion gate
   on a held-out drifted window, promote only if the gate passes.
5. Measure serving latency. Writes metrics.json + sample_output.txt.
"""
import json
import time

from app import data as data_mod
from app.model import evaluate, train_logistic
from app.registry import Registry
from app.service import PredictionService


def main():
    lines = []

    def log(text=""):
        print(text)
        lines.append(text)

    rows = data_mod.generate(4000, seed=42)
    train, test = data_mod.split(rows)
    champion = train_logistic(
        data_mod.feature_matrix(train), [r.label for r in train], data_mod.FEATURES)
    held_out = evaluate(champion.predict_proba(data_mod.feature_matrix(test)),
                        [r.label for r in test])
    champion.metrics = held_out  # registry stores honest held-out metrics
    registry = Registry()
    registry.register(champion, note="champion trained on pre-hike world")
    service = PredictionService(registry, train)
    log("== 1. Champion trained (old world) ==")
    log(f"train n={len(train)}  held-out n={len(test)}  "
        f"fingerprint={champion.fingerprint()}")
    log(f"held-out: AUC={held_out['auc']} F1={held_out['f1']} "
        f"precision={held_out['precision']} recall={held_out['recall']} "
        f"log-loss={held_out['log_loss']} ECE={held_out['ece']}")
    log(f"coefficients (standardised): {champion.coefficients()}")

    fresh = data_mod.generate(1500, seed=123)  # same world, new sample
    decision = service.retraining_decision(fresh)
    log("\n== 2. Fresh same-world window ==")
    log(f"max PSI={decision['drift']['max_psi']} overall={decision['drift']['overall']} "
        f"prediction PSI={decision['drift']['prediction_drift']['psi']}")
    log(f"retrain={decision['retrain']} ({'; '.join(decision['reasons'])})")

    drifted = data_mod.generate(3000, seed=999, drift=True)
    decision = service.retraining_decision(drifted)
    log("\n== 3. Drifted window (price-hike world) ==")
    for name, f in decision["drift"]["features"].items():
        log(f"  {name:24s} PSI={f['psi']:.4f} KS={f['ks']:.4f} {f['severity']:7s} "
            f"mean {f['reference_mean']} -> {f['current_mean']}")
    log(f"prediction PSI={decision['drift']['prediction_drift']['psi']} "
        f"mean score {decision['drift']['prediction_drift']['reference_mean_score']} "
        f"-> {decision['drift']['prediction_drift']['current_mean_score']}")
    perf = decision["current_performance"]
    log(f"champion on drifted labels: AUC={perf['auc']} F1={perf['f1']} ECE={perf['ece']}")
    log(f"retrain={decision['retrain']}")
    for reason in decision["reasons"]:
        log(f"  - {reason}")

    d_train, d_test = data_mod.split(drifted, seed=11)
    challenger = train_logistic(
        data_mod.feature_matrix(d_train), [r.label for r in d_train], data_mod.FEATURES)
    entry = registry.register(challenger, note="challenger trained on drifted world")
    # Shadow-score 500 drifted customers before any promotion.
    for row in d_test[:500]:
        service.predict(row.features)
    health = service.health()
    log("\n== 4. Challenger + shadow scoring + promotion gate ==")
    log(f"shadow compared={health['shadow_compared']} "
        f"disagreement rate={health['shadow_disagreement_rate']}")
    champ_metrics = evaluate(champion.predict_proba(data_mod.feature_matrix(d_test)),
                             [r.label for r in d_test])
    chall_metrics = evaluate(challenger.predict_proba(data_mod.feature_matrix(d_test)),
                             [r.label for r in d_test])
    challenger.metrics = chall_metrics
    log(f"on held-out drifted window: champion AUC={champ_metrics['auc']} "
        f"F1={champ_metrics['f1']} ECE={champ_metrics['ece']} | "
        f"challenger AUC={chall_metrics['auc']} F1={chall_metrics['f1']} "
        f"ECE={chall_metrics['ece']}")
    gate = registry.evaluate_promotion(entry, chall_metrics, champ_metrics)
    registry.promote(entry, gate)
    log(f"gate promote={gate['promote']} AUC gain={gate['auc_gain']:+.4f} "
        f"({'; '.join(gate['reasons'])})")
    log(f"now serving: {registry.champion()['version']} "
        f"fp={registry.champion()['model'].fingerprint()}")

    sample = [r.features for r in d_test[:2000]]
    start = time.perf_counter()
    for payload in sample:
        service.predict(payload)
    elapsed = time.perf_counter() - start
    log("\n== 5. Serving latency ==")
    log(f"{len(sample)} predictions in {elapsed:.3f}s "
        f"({len(sample) / elapsed:.0f}/s, p95 {service.health()['p95_latency_ms']} ms)")

    metrics = {
        "champion_held_out": held_out,
        "coefficients": champion.coefficients(),
        "fresh_window_max_psi": service.check_drift(fresh)["max_psi"],
        "drifted_features": decision["drift"]["features"],
        "drifted_prediction_psi": decision["drift"]["prediction_drift"]["psi"],
        "champion_on_drifted": champ_metrics,
        "challenger_on_drifted": chall_metrics,
        "gate": gate,
        "shadow_disagreement_rate": health["shadow_disagreement_rate"],
        "predictions_per_second": round(len(sample) / elapsed),
        "registry": registry.summary(),
    }
    with open("metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open("sample_output.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    log("\nwrote metrics.json and sample_output.txt")


if __name__ == "__main__":
    main()
