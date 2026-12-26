# DriftGuard architecture

## Lifecycle

```
generate/train ──> Registry (v1 champion) ──> PredictionService ──> HTTP API
                        ^                            |
                        |                     drift check on window
                   promotion gate                    |
                        ^                     retraining decision
                        |                            |
                   challenger <── retrain on new window + shadow scoring
```

## Invariants

1. Exactly one champion serves traffic; challengers only shadow-score.
2. No promotion without beating the gate on a shared held-out window.
3. Every registry transition and retraining decision is audit-logged
   with reasons, including rejections and "no trigger fired".
4. A prediction always names its model version and fingerprint.
5. Invalid features are rejected before scoring, never silently clipped.

## Thresholds

| Signal | Watch | Drift / trigger |
|---|---|---|
| Feature PSI | 0.10 | 0.25 |
| Prediction PSI | 0.10 | 0.25 |
| AUC drop vs validation | — | 0.05 |
| ECE (retrain) | — | 0.10 |
| Promotion AUC margin | — | +0.005 |
| Promotion F1 tolerance | — | −0.01 |
| Promotion ECE cap | — | 0.08 |
