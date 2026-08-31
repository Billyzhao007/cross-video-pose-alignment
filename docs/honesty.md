# 诚实性清单（VideoGYM → 本仓）

| 旧声称 | 处理 |
|---|---|
| Qwen/教练反馈（`demonstrate/app.py` 硬编码 HTML） | 迁入 `demos/mockup/` 并标注 mockup；主线可选 `demos/vlm_coach.py`（需智谱 key） |
| 延迟 29.3ms vs 724.6ms | 原仓无 `perf_counter`；以 `scripts/benchmark_latency.py` 重测为准 |
| 分类器 94.48% | 见 `docs/classifier_unreproducible.md` |
| 特征 38 维（论文） | 代码实际 32 维；以代码与测试为准 |
| val MSE 0.00455（14 对 / 3 val） | 样本过少无统计意义；以全量 + LOSO 新结果为准 |
