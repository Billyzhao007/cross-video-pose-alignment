#!/usr/bin/env python3
"""延迟 benchmark：MediaPipe 提取 vs 神经网络对齐推理，真测落盘。"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvpa import FEATURE_DIM  # noqa: E402
from cvpa.device import get_device  # noqa: E402
from cvpa.dtw import align_features  # noqa: E402
from cvpa.models import DualLSTMAlignment, TCNAlignment, TransformerAlignment  # noqa: E402


def synth_pair(t_a: int = 120, t_r: int = 100, dim: int = FEATURE_DIM, seed: int = 0):
    rng = np.random.default_rng(seed)
    ref = rng.normal(size=(t_r, dim)).astype(np.float32)
    idx = np.linspace(0, t_r - 1, t_a)
    actual = np.stack(
        [np.interp(idx, np.arange(t_r), ref[:, d]) for d in range(dim)], axis=1
    ).astype(np.float32)
    actual += rng.normal(0, 0.05, actual.shape).astype(np.float32)
    return actual, ref


@torch.no_grad()
def bench_model(model, actual, ref, device, warmup: int = 5, repeats: int = 50) -> dict:
    model = model.to(device).eval()
    a = torch.from_numpy(actual).unsqueeze(0).to(device)
    r = torch.from_numpy(ref).unsqueeze(0).to(device)
    t = max(a.shape[1], r.shape[1])
    if a.shape[1] < t:
        a = torch.nn.functional.pad(a, (0, 0, 0, t - a.shape[1]))
    if r.shape[1] < t:
        r = torch.nn.functional.pad(r, (0, 0, 0, t - r.shape[1]))

    for _ in range(warmup):
        _ = model(a, r)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = model(a, r)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    arr = np.asarray(times)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "repeats": repeats,
    }


def bench_dtw(actual, ref, repeats: int = 20) -> dict:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        align_features(actual, ref)
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(times)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "repeats": repeats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seq-len", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="可选：测 MediaPipe 整段提取延迟（子进程，可能较慢）",
    )
    parser.add_argument(
        "--with-mediapipe",
        action="store_true",
        help="额外测 MediaPipe（默认跳过：部分 macOS 原生层会 abort）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "results" / "claims" / "latency_benchmark.json"),
    )
    args = parser.parse_args()

    device = get_device(args.device)
    actual, ref = synth_pair(t_a=args.seq_len, t_r=args.seq_len)

    results = {
        "claim_id": "bench.latency",
        "claim": "神经网络对齐推理 vs 经典 DTW 延迟真测（perf_counter）",
        "command": "uv run python scripts/benchmark_latency.py",
        "result_path": "results/claims/latency_benchmark.json",
        "device": str(device),
        "seq_len": args.seq_len,
        "feature_dim": FEATURE_DIM,
        "models": {},
        "dtw": bench_dtw(actual, ref, repeats=min(20, args.repeats)),
        "generated_at": datetime.now(UTC).isoformat(),
        "disclaimer": (
            "旧论文声称的 29.3ms vs 724.6ms 在原仓库无 perf_counter 支撑；"
            "本文件为重新实测结果，不得回填旧论文数字。"
        ),
    }

    models = {
        "lstm": DualLSTMAlignment(FEATURE_DIM),
        "tcn": TCNAlignment(FEATURE_DIM),
        "transformer": TransformerAlignment(FEATURE_DIM),
    }
    for name, model in models.items():
        results["models"][name] = bench_model(
            model, actual, ref, device, repeats=args.repeats
        )
        print(f"{name}: {results['models'][name]['mean_ms']:.2f} ms")

    print(f"dtw: {results['dtw']['mean_ms']:.2f} ms")

    if args.with_mediapipe:
        import subprocess

        video = Path(args.video) if args.video else None
        if video is None:
            cand = list((ROOT / "data" / "raw" / "data0").rglob("*.mp4"))
            video = cand[0] if cand else None
        mp_path = ROOT / "models" / "pose_landmarker.task"
        if video and mp_path.exists():
            print(f"MediaPipe 子进程: {video.name} ...")
            code = (
                "import time,sys; from pathlib import Path; "
                "ROOT=Path(sys.argv[1]); "
                "sys.path.insert(0,str(ROOT)); "
                "from cvpa.features import extract_skeleton_from_video, compute_skeleton_features; "
                "t0=time.perf_counter(); "
                "sk,_=extract_skeleton_from_video(sys.argv[2],sys.argv[3]); "
                "compute_skeleton_features(sk); "
                "print(len(sk), (time.perf_counter()-t0)*1000)"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code, str(ROOT), str(video), str(mp_path)],
                capture_output=True,
                text=True,
                timeout=600,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                n_frames, ms = proc.stdout.strip().split()
                results["mediapipe_extract"] = {
                    "video": str(video),
                    "n_frames": int(float(n_frames)),
                    "mean_ms": float(ms),
                    "per_frame_ms": float(ms) / max(int(float(n_frames)), 1),
                    "note": "子进程整段提取",
                }
            else:
                results["mediapipe_extract"] = {
                    "skipped": True,
                    "returncode": proc.returncode,
                    "stderr_tail": (proc.stderr or "")[-500:],
                    "platform": platform.platform(),
                }
        else:
            results["mediapipe_extract"] = {"skipped": True, "reason": "video/model missing"}
    else:
        results["mediapipe_extract"] = {
            "skipped": True,
            "reason": "默认跳过；加 --with-mediapipe 单独测（macOS 上可能 abort）",
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
