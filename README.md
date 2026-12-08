# Cross-Video Pose Alignment

Temporal alignment of exercise pose sequences across videos. For each frame of a user's video, the model predicts the matching frame in a reference video of the same exercise. Pipeline: MediaPipe pose features → DTW pseudo-labels → LSTM, TCN and Transformer aligners (Soft-DTW loss optional), compared with leave-one-subset-out (LOSO) evaluation.

This is a from-scratch reimplementation and evaluation of the alignment component of an earlier team prototype for AI fitness coaching. The MediaPipe feature-extraction routine is adapted from that prototype. Everything else, including the models, evaluation, latency benchmark and claims, was rebuilt here. Raw videos are not included.

## Reproducible claims

| Claim | Command | Result |
|---|---|---|
| Frames with no detected pose use the same 32-dimensional feature as normal frames (the prototype used a 20-dimensional zero vector). | `uv run pytest tests/test_features.py -q` | pytest |
| Device selection supports Apple MPS. | `uv run pytest tests/test_device.py -q` | pytest |
| Data coverage: 7 subsets, 172 video pairs. | `uv run python scripts/report_progress.py` | [`data/processed/global_index.json`](data/processed/global_index.json), [`results/claims/data_prepare_status.json`](results/claims/data_prepare_status.json) |
| Spot check of DTW pseudo-label monotonicity | `uv run python scripts/audit_dtw_labels.py` | [`results/claims/dtw_label_audit.json`](results/claims/dtw_label_audit.json) |
| LOSO alignment evaluation (frame MAE, monotonicity) | `uv run python scripts/evaluate_loso.py --epochs 10` | [`results/claims/loso.json`](results/claims/loso.json) |
| Measured inference latency (`perf_counter`) | `uv run python scripts/benchmark_latency.py --skip-mediapipe` | [`results/claims/latency_benchmark.json`](results/claims/latency_benchmark.json) |

### Results

**LOSO**: 172 pairs, 7 folds (one exercise subset held out per fold), 10 epochs, MPS. Errors are measured against DTW-derived targets, not human-annotated alignments.

| Model | Mean frame MAE | Monotonicity violation rate |
|---|---:|---:|
| LSTM | 9.623 | 0.0156 |
| TCN | 9.347 | 0.0158 |
| Transformer | **7.077** | **0.0058** |

**Latency**: MPS, sequence length 120.

| Method | Mean ms |
|---|---:|
| LSTM | 9.72 |
| TCN | 3.91 |
| Transformer | 7.78 |
| Classical DTW | 5.43 |

### Not claimed

- **The prototype's action-classifier accuracy** is not reproducible here: its training data (Fit3D plus a Kaggle workout set) and weights are unavailable, and the classifier was a teammate's component. See [`docs/classifier_unreproducible.md`](docs/classifier_unreproducible.md).
- **Latency figures from the prototype** were not measured with a timer. They are replaced by the benchmark above.
- **VLM coaching feedback.** The prototype's UI text was hardcoded and now sits in `demos/mockup/`, labelled as a mockup. `demos/vlm_coach.py` makes a real GLM-4V call when `ZHIPU_API_KEY` is set and fails loudly otherwise.

See [`docs/honesty.md`](docs/honesty.md) for the full list.

## Quick start

Without videos, use synthetic data:

```bash
uv sync --group dev
uv run pytest
uv run python scripts/make_synthetic_processed.py
uv run python scripts/train_alignment.py --model tcn --epochs 5 --soft-dtw-weight 0.01
uv run python scripts/evaluate_loso.py --epochs 3
```

With your own videos, place them and the MediaPipe `pose_landmarker.task` model as described in [`data/README.md`](data/README.md). Then run:

```bash
uv run python scripts/prepare_training_data.py   # resumable; progress in data/processed/progress.json
uv run python scripts/evaluate_loso.py --epochs 10
uv run python scripts/benchmark_latency.py
```

## Fixes relative to the prototype

1. Features for missing-pose frames match the 32-dimensional feature size (they were `zeros(20)`).
2. Device order is `cuda` → `mps` → `cpu`.
3. A full 7-subset data pipeline that can resume after interruption.
4. TCN and Transformer aligners, plus an optional Soft-DTW loss, compared against an LSTM baseline.
5. Leave-one-subset-out evaluation instead of a 3-pair validation split.

## Layout

```text
cvpa/              features, DTW, Soft-DTW, models, metrics
scripts/           data prep, training, LOSO, latency benchmark
data/processed/    per-pair metadata and DTW statistics (no videos)
demos/             VLM coaching demo and the labelled UI mockup
docs/              non-reproducibility notes
results/claims/    claim JSON files
```

## License

No license yet; all rights reserved. Video data belongs to its original collectors and is not distributed.
