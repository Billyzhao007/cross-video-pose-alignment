#!/usr/bin/env python3
"""生成合成 processed 数据，便于无视频时跑通训练/评测/CI。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvpa import FEATURE_DIM  # noqa: E402
from cvpa.dtw import align_features  # noqa: E402


def make_subset(out: Path, subset: str, n_samples: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    t_ref = 80
    ref = rng.normal(size=(t_ref, FEATURE_DIM)).astype(np.float64)
    sub = out / subset
    sub.mkdir(parents=True, exist_ok=True)
    np.save(sub / "ref_features.npy", ref)
    np.save(sub / "ref_skeletons.npy", rng.normal(size=(t_ref, 22, 3)))
    samples = []
    for i in range(n_samples):
        t_a = int(rng.integers(70, 100))
        idx = np.linspace(0, t_ref - 1, t_a)
        actual = np.stack(
            [np.interp(idx, np.arange(t_ref), ref[:, d]) for d in range(FEATURE_DIM)],
            axis=1,
        )
        actual += rng.normal(0, 0.02, actual.shape)
        # 故意放一帧「缺失」零向量，验证 FEATURE_DIM
        if t_a > 10:
            actual[5] = 0.0
        _, alignment = align_features(actual, ref)
        sid = f"{subset}_s{i:02d}"
        sd = sub / sid
        sd.mkdir(parents=True, exist_ok=True)
        np.save(sd / "actual_features.npy", actual.astype(np.float32))
        np.save(sd / "alignment_vector.npy", alignment)
        samples.append({"sample_id": sid, "video_name": f"{sid}.mp4"})
    meta = {
        "subset": subset,
        "ref_video": f"{subset}_ref.mp4",
        "num_samples": n_samples,
        "samples": samples,
        "rel_ref_features": f"{subset}/ref_features.npy",
        "synthetic": True,
    }
    with open(sub / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "processed"))
    parser.add_argument("--subsets", type=int, default=3)
    parser.add_argument("--per-subset", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [f"synth_{i}" for i in range(args.subsets)]
    for i, name in enumerate(names):
        make_subset(out, name, args.per_subset, seed=100 + i)

    # rebuild index（与 prepare 脚本一致）
    samples = []
    for name in names:
        with open(out / name / "metadata.json", encoding="utf-8") as f:
            meta = json.load(f)
        for s in meta["samples"]:
            samples.append(
                {
                    "subset": name,
                    "sample_id": s["sample_id"],
                    "rel_sample_dir": f"{name}/{s['sample_id']}",
                    "rel_ref_features": f"{name}/ref_features.npy",
                }
            )
    index = {
        "num_samples": len(samples),
        "num_subsets": len(names),
        "samples": samples,
        "synthetic": True,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    with open(out / "global_index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print(f"wrote synthetic {index['num_samples']} samples -> {out}")


if __name__ == "__main__":
    main()
