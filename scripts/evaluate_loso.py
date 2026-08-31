#!/usr/bin/env python3
"""Leave-one-subset-out 评测：帧级 MAE、单调性违反率、DTW 距离。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvpa import FEATURE_DIM  # noqa: E402
from cvpa.dataset import MultiSubsetAlignmentDataset  # noqa: E402
from cvpa.device import get_device  # noqa: E402
from cvpa.metrics import evaluate_alignment  # noqa: E402
from cvpa.models import build_model  # noqa: E402
from cvpa.soft_dtw import masked_mse  # noqa: E402


def load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    name = ckpt.get("model_name", "lstm")
    kwargs = {"hidden_dim": ckpt.get("hidden_dim", 128)}
    if name == "transformer":
        kwargs["nhead"] = 4
        kwargs["num_layers"] = 2
    model = build_model(name, ckpt.get("input_dim", FEATURE_DIM), **kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, name


@torch.no_grad()
def predict_alignment(model, batch, device):
    actual = batch["actual_features"].to(device)
    ref = batch["ref_features"].to(device)
    pred_norm = model(actual, ref).cpu().numpy()
    results = []
    for i in range(len(batch["sample_id"])):
        a_len = int(batch["actual_len"][i])
        r_len = int(batch["ref_len"][i])
        pn = pred_norm[i, :a_len]
        pred_idx = np.clip((pn * max(r_len - 1, 1)).astype(np.int64), 0, max(r_len - 1, 0))
        target = batch["alignment"][i, :a_len].numpy()
        actual_feat = batch["actual_features"][i, :a_len].numpy()
        ref_feat = batch["ref_features"][i, :r_len].numpy()
        metrics = evaluate_alignment(pred_idx, target, actual_feat, ref_feat)
        metrics["sample_id"] = batch["sample_id"][i]
        metrics["subset"] = batch["subset"][i]
        results.append(metrics)
    return results


def train_quick(model, loader, device, epochs: int = 5, lr: float = 1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            actual = batch["actual_features"].to(device)
            ref = batch["ref_features"].to(device)
            target = batch["alignment_normalized"].to(device)
            a_lens = batch["actual_len"]
            if not torch.is_tensor(a_lens):
                a_lens = torch.tensor(a_lens)
            a_lens = a_lens.to(device)
            pred = model(actual, ref)
            loss = masked_mse(pred, target, a_lens)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=str, default=str(ROOT / "data" / "processed"))
    parser.add_argument("--models", type=str, default="lstm,tcn,transformer")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "claims" / "loso.json"))
    args = parser.parse_args()

    device = get_device(args.device)
    ds = MultiSubsetAlignmentDataset(args.processed, max_seq_len=args.max_seq_len)
    subsets = ds.subsets()
    if len(subsets) < 2:
        raise SystemExit(f"LOSO 需要 ≥2 个子集，当前: {subsets}")

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    fold_results = []

    for holdout in subsets:
        train_idx = ds.indices_excluding(holdout)
        val_idx = ds.indices_for_subset(holdout)
        if not train_idx or not val_idx:
            continue
        train_loader = DataLoader(Subset(ds, train_idx), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(Subset(ds, val_idx), batch_size=1, shuffle=False)

        for mname in model_names:
            model = build_model(mname, FEATURE_DIM, hidden_dim=128).to(device)
            train_quick(model, train_loader, device, epochs=args.epochs)
            all_metrics = []
            for batch in val_loader:
                all_metrics.extend(predict_alignment(model, batch, device))
            summary = {
                "holdout_subset": holdout,
                "model": mname,
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "mean_frame_mae": float(np.mean([m["frame_mae"] for m in all_metrics])),
                "mean_monotonicity_violation_rate": float(
                    np.mean([m["monotonicity_violation_rate"] for m in all_metrics])
                ),
                "mean_dtw_distance": float(
                    np.nanmean([m.get("dtw_distance", np.nan) for m in all_metrics])
                ),
                "per_sample": all_metrics,
            }
            fold_results.append(summary)
            print(
                f"holdout={holdout} model={mname} "
                f"MAE={summary['mean_frame_mae']:.3f} "
                f"mono={summary['mean_monotonicity_violation_rate']:.4f}"
            )

    # 按模型聚合
    by_model: dict[str, list] = {}
    for fr in fold_results:
        by_model.setdefault(fr["model"], []).append(fr)

    aggregate = {}
    for mname, folds in by_model.items():
        aggregate[mname] = {
            "mean_frame_mae": float(np.mean([f["mean_frame_mae"] for f in folds])),
            "mean_monotonicity_violation_rate": float(
                np.mean([f["mean_monotonicity_violation_rate"] for f in folds])
            ),
            "n_folds": len(folds),
        }

    payload = {
        "claim_id": "eval.loso",
        "claim": "leave-one-subset-out 对齐评测（帧 MAE / 单调性违反率 / DTW）",
        "command": "uv run python scripts/evaluate_loso.py",
        "result_path": "results/claims/loso.json",
        "device": str(device),
        "aggregate": aggregate,
        "folds": [
            {k: v for k, v in fr.items() if k != "per_sample"} for fr in fold_results
        ],
        "generated_at": datetime.now(UTC).isoformat(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
