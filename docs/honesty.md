# Claims audit: earlier prototype → this repository

| Earlier claim | How it is handled here |
|---|---|
| VLM coaching feedback (hardcoded HTML in the prototype UI) | Moved to `demos/mockup/` and labelled as a mockup. `demos/vlm_coach.py` makes a real GLM-4V call and needs `ZHIPU_API_KEY`. |
| 29.3 ms vs. 724.6 ms latency | The prototype has no timing code. Replaced by `scripts/benchmark_latency.py` (MPS: LSTM 9.72 ms, TCN 3.91 ms, Transformer 7.78 ms, DTW 5.43 ms; see [`latency_benchmark.json`](../results/claims/latency_benchmark.json)). |
| 94.48% action-classifier accuracy | Not reproducible; see [`classifier_unreproducible.md`](classifier_unreproducible.md). |
| 38-dimensional features | The code uses 32 dimensions (16 joints × xy). Code and tests are authoritative. |
| Validation MSE 0.00455 (14 pairs, 3 for validation) | Too few samples to mean anything. Replaced by all 172 pairs with LOSO. |
| Alignment evaluation (14-pair smoke test) | All 172 pairs, 7 folds, 10 epochs (MPS): frame MAE / monotonicity violation rate of LSTM 9.623 / 0.0156, TCN 9.347 / 0.0158, Transformer **7.077 / 0.0058** ([`loso.json`](../results/claims/loso.json); `uv run python scripts/evaluate_loso.py --epochs 10`). |
