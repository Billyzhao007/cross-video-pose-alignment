#!/usr/bin/env python3
"""DTW 伪标签质检：抽检单调性违反率并落盘。"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvpa.dtw import monotonicity_violation_rate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=str, default=str(ROOT / "data" / "processed"))
    parser.add_argument("--sample-n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "results" / "claims" / "dtw_label_audit.json"),
    )
    args = parser.parse_args()

    processed = Path(args.processed)
    index_path = processed / "global_index.json"
    if not index_path.exists():
        raise SystemExit("缺少 global_index.json，请先跑 prepare_training_data")

    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)

    samples = index["samples"]
    rng = random.Random(args.seed)
    picked = samples if len(samples) <= args.sample_n else rng.sample(samples, args.sample_n)

    rows = []
    for s in picked:
        align = np.load(processed / s["rel_sample_dir"] / "alignment_vector.npy")
        rate = monotonicity_violation_rate(align)
        rows.append(
            {
                "subset": s["subset"],
                "sample_id": s["sample_id"],
                "length": int(len(align)),
                "monotonicity_violation_rate": rate,
                "is_monotonic": rate == 0.0,
            }
        )

    rates = [r["monotonicity_violation_rate"] for r in rows]
    payload = {
        "claim_id": "data.dtw_audit",
        "claim": "DTW 伪标签单调性抽检（无窗口约束的全局欧氏 DTW 可能非单调）",
        "command": "uv run python scripts/audit_dtw_labels.py",
        "result_path": "results/claims/dtw_label_audit.json",
        "n_audited": len(rows),
        "n_total": len(samples),
        "mean_violation_rate": float(np.mean(rates)) if rates else None,
        "pct_fully_monotonic": float(np.mean([r["is_monotonic"] for r in rows])) if rows else None,
        "samples": rows,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        f"audited={len(rows)} mean_violation={payload['mean_violation_rate']} "
        f"fully_mono={payload['pct_fully_monotonic']}"
    )


if __name__ == "__main__":
    main()
