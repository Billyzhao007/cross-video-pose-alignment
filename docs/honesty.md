# 诚实性清单（VideoGYM → 本仓）

| 旧声称 | 处理 |
|---|---|
| Qwen/教练反馈（`demonstrate/app.py` 硬编码 HTML） | 迁入 `demos/mockup/` 并标注 mockup；主线可选 `demos/vlm_coach.py`（需智谱 key） |
| 延迟 29.3ms vs 724.6ms | 原仓无 `perf_counter`；以 `scripts/benchmark_latency.py` 重测为准（MPS：LSTM 9.72ms / TCN 3.91ms / Transformer 7.78ms / DTW 5.43ms → [`results/claims/latency_benchmark.json`](../results/claims/latency_benchmark.json)） |
| 分类器 94.48% | 见 `docs/classifier_unreproducible.md` |
| 特征 38 维（论文） | 代码实际 32 维；以代码与测试为准 |
| val MSE 0.00455（14 对 / 3 val） | 样本过少无统计意义；已以全量 172 对 + LOSO 取代 |
| LOSO 对齐（旧仓仅 14 对 smoke） | 全量 172 对、7 folds、10 epochs（MPS）：LSTM MAE 9.623 / mono 0.0156；TCN 9.347 / 0.0158；Transformer **7.077 / 0.0058**（best）→ [`results/claims/loso.json`](../results/claims/loso.json)；复现：`uv run python scripts/evaluate_loso.py --epochs 10` |
