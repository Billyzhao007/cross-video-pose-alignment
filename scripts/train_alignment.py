#!/usr/bin/env python3
"""训练对齐模型（LSTM / TCN / Transformer），支持 Soft-DTW 辅助损失与 MPS。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvpa import FEATURE_DIM  # noqa: E402
from cvpa.dataset import MultiSubsetAlignmentDataset  # noqa: E402
from cvpa.device import get_device  # noqa: E402
from cvpa.models import build_model  # noqa: E402
from cvpa.soft_dtw import masked_mse, soft_dtw_loss  # noqa: E402


def train_epoch(model, loader, optimizer, device, use_soft_dtw: bool, soft_dtw_weight: float):
    model.train()
    total = 0.0
    n = 0
    for batch in tqdm(loader, desc="train", leave=False):
        actual = batch["actual_features"].to(device)
        ref = batch["ref_features"].to(device)
        target = batch["alignment_normalized"].to(device)
        a_lens = batch["actual_len"]
        r_lens = batch["ref_len"]
        if not torch.is_tensor(a_lens):
            a_lens = torch.tensor(a_lens)
            r_lens = torch.tensor(r_lens)
        a_lens = a_lens.to(device)
        r_lens = r_lens.to(device)

        pred = model(actual, ref)
        loss = masked_mse(pred, target, a_lens)
        if use_soft_dtw and soft_dtw_weight > 0:
            # Soft-DTW 在长序列上很慢；训练时对长度截断到 64 帧做辅助
            max_s = 64
            a_s = actual[:, :max_s]
            r_s = ref[:, :max_s]
            p_s = pred[:, :max_s]
            a_l = torch.clamp(a_lens, max=max_s)
            r_l = torch.clamp(r_lens, max=max_s)
            sdtw = soft_dtw_loss(a_s, r_s, p_s, a_l, r_l, gamma=0.1)
            loss = loss + soft_dtw_weight * sdtw

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.item())
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    total = 0.0
    n = 0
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
        total += float(loss.item())
        n += 1
    return total / max(n, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=str, default=str(ROOT / "data" / "processed"))
    parser.add_argument("--model", type=str, default="lstm", choices=["lstm", "tcn", "transformer"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--soft-dtw-weight", type=float, default=0.0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--holdout-subset", type=str, default=None, help="留一子集作验证")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--max-seq-len", type=int, default=256)
    args = parser.parse_args()

    device = get_device(args.device)
    ds = MultiSubsetAlignmentDataset(args.processed, max_seq_len=args.max_seq_len)
    if len(ds) == 0:
        raise SystemExit("无训练样本：请先运行 scripts/prepare_training_data.py")

    if args.holdout_subset:
        train_idx = ds.indices_excluding(args.holdout_subset)
        val_idx = ds.indices_for_subset(args.holdout_subset)
        if not val_idx:
            raise SystemExit(f"holdout 子集无样本: {args.holdout_subset}")
    else:
        # 简单 80/20
        n = len(ds)
        perm = list(range(n))
        # 固定划分
        g = torch.Generator().manual_seed(42)
        perm = torch.randperm(n, generator=g).tolist()
        split = max(1, int(0.2 * n))
        val_idx = perm[:split]
        train_idx = perm[split:]

    train_loader = DataLoader(Subset(ds, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(ds, val_idx), batch_size=args.batch_size, shuffle=False)

    model_kwargs = {"hidden_dim": args.hidden}
    if args.model == "transformer":
        model_kwargs["nhead"] = 4
        model_kwargs["num_layers"] = 2
    model = build_model(args.model, FEATURE_DIM, **model_kwargs).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.out or ROOT / "models" / f"alignment_{args.model}")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    history = {"train": [], "val": []}
    best = float("inf")
    print(f"device={device} model={args.model} train={len(train_idx)} val={len(val_idx)}")
    print(f"params={sum(p.numel() for p in model.parameters())}")

    for epoch in range(args.epochs):
        tr = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            use_soft_dtw=args.soft_dtw_weight > 0,
            soft_dtw_weight=args.soft_dtw_weight,
        )
        va = eval_epoch(model, val_loader, device)
        history["train"].append(tr)
        history["val"].append(va)
        print(f"epoch {epoch + 1}/{args.epochs} train={tr:.4f} val={va:.4f}")
        if va < best:
            best = va
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model,
                    "input_dim": FEATURE_DIM,
                    "hidden_dim": args.hidden,
                    "val_loss": va,
                    "epoch": epoch,
                    "holdout_subset": args.holdout_subset,
                },
                out_dir / "best_model.pt",
            )

    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    claim = {
        "claim_id": f"train.{args.model}",
        "claim": f"{args.model} 最佳 val MSE={best:.6f}",
        "command": f"uv run python scripts/train_alignment.py --model {args.model}",
        "result_path": str((out_dir / "training_history.json").relative_to(ROOT)),
        "best_val_mse": best,
        "device": str(device),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "generated_at": datetime.now(UTC).isoformat(),
    }
    claim_path = ROOT / "results" / "claims" / f"train_{args.model}.json"
    with open(claim_path, "w", encoding="utf-8") as f:
        json.dump(claim, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"best_val={best:.6f} wrote {claim_path}")


if __name__ == "__main__":
    main()
