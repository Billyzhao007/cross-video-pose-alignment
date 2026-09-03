#!/usr/bin/env python3
"""全量准备训练数据：7 子集 DTW 伪标签，可恢复进度。

输出写入 data/processed/，不修改旧 VideoGYM 目录。
视频默认通过 data/raw/data0 symlink 读取。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvpa.dtw import align_features, monotonicity_violation_rate  # noqa: E402
from cvpa.features import (  # noqa: E402
    compute_skeleton_features,
    default_pose_model_path,
    extract_skeleton_from_video,
)

SUBSET_VIDEO_GLOBS = {
    # subset_name -> relative path under data0 containing mp4s
    "bench_press1": "bench_press1/bench_press",
    "bench_press2": "bench_press2/bench_press",
    "bench_press3": "bench_press3/bench_press",
    "shoulder_press": "shoulder_press/shoulder_press",
    "squat1": "squat1/12月22日",
    "squat2": "squat2/squat",
    "squat3": "squat3/squat3",
}


def count_expected_pairs(data0: Path) -> int:
    total = 0
    for rel in SUBSET_VIDEO_GLOBS.values():
        d = data0 / rel
        if d.exists():
            total += max(0, len(find_videos(d)) - 1)
    return total


def find_videos(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.mp4"))


def load_progress(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {
        "started_at": datetime.now(UTC).isoformat(),
        "completed": {},  # subset -> [sample_ids]
        "failed": [],
        "subset_meta": {},
    }


def enrich_progress(
    progress: dict, *, total_pairs: int | None = None, current_subset: str | None = None
) -> None:
    if total_pairs is not None:
        progress["total_pairs"] = total_pairs
    if current_subset is not None:
        progress["current_subset"] = current_subset
    progress["completed_pairs"] = sum(len(v) for v in progress.get("completed", {}).values())
    failed = progress.get("failed", [])
    progress["errors"] = failed[-50:]
    progress["last_updated"] = datetime.now(UTC).isoformat()


def save_progress(path: Path, progress: dict) -> None:
    enrich_progress(progress)
    progress["updated_at"] = progress.get("last_updated") or datetime.now(UTC).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def process_subset(
    subset: str,
    video_dir: Path,
    out_dir: Path,
    model_path: str,
    progress: dict,
    progress_path: Path,
    skip_existing: bool = True,
) -> dict:
    videos = find_videos(video_dir)
    if not videos:
        raise FileNotFoundError(f"子集 {subset} 无 mp4: {video_dir}")

    ref_video = videos[0]
    actual_videos = videos[1:]
    subset_out = out_dir / subset
    subset_out.mkdir(parents=True, exist_ok=True)

    done = set(progress.get("completed", {}).get(subset, []))

    # 参考骨架
    ref_skel_path = subset_out / "ref_skeletons.npy"
    ref_feat_path = subset_out / "ref_features.npy"
    ref_ts_path = subset_out / "ref_timestamps.npy"

    if ref_feat_path.exists() and skip_existing:
        ref_skeletons = np.load(ref_skel_path)
        ref_features = np.load(ref_feat_path)
        ref_timestamps = np.load(ref_ts_path)
        print(f"[{subset}] 复用已有 ref 特征 {ref_features.shape}")
    else:
        print(f"[{subset}] 提取参考: {ref_video.name}")
        t0 = time.perf_counter()
        ref_skeletons, ref_timestamps = extract_skeleton_from_video(str(ref_video), model_path)
        ref_features = compute_skeleton_features(ref_skeletons)
        np.save(ref_skel_path, ref_skeletons)
        np.save(ref_feat_path, ref_features)
        np.save(ref_ts_path, ref_timestamps)
        print(f"[{subset}] ref 完成 {ref_features.shape} 用时 {time.perf_counter() - t0:.1f}s")

    samples_meta = []
    mono_rates = []

    for video_path in tqdm(actual_videos, desc=subset):
        sample_id = video_path.stem
        sample_dir = subset_out / sample_id
        align_path = sample_dir / "alignment_vector.npy"
        feat_path = sample_dir / "actual_features.npy"

        if skip_existing and sample_id in done and align_path.exists() and feat_path.exists():
            samples_meta.append(
                {
                    "sample_id": sample_id,
                    "video_name": video_path.name,
                    "skipped": True,
                }
            )
            continue

        try:
            t0 = time.perf_counter()
            actual_skel, actual_ts = extract_skeleton_from_video(str(video_path), model_path)
            actual_feat = compute_skeleton_features(actual_skel)
            distance, alignment = align_features(actual_feat, ref_features)
            mono = monotonicity_violation_rate(alignment)
            mono_rates.append(mono)

            sample_dir.mkdir(parents=True, exist_ok=True)
            np.save(sample_dir / "actual_skeletons.npy", actual_skel)
            np.save(feat_path, actual_feat)
            np.save(sample_dir / "actual_timestamps.npy", actual_ts)
            np.save(align_path, alignment)
            with open(sample_dir / "pair_meta.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "sample_id": sample_id,
                        "video_name": video_path.name,
                        "dtw_distance": distance,
                        "monotonicity_violation_rate": mono,
                        "actual_features_shape": list(actual_feat.shape),
                        "ref_features_shape": list(ref_features.shape),
                        "elapsed_sec": time.perf_counter() - t0,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            done.add(sample_id)
            progress.setdefault("completed", {})[subset] = sorted(done)
            save_progress(progress_path, progress)

            samples_meta.append(
                {
                    "sample_id": sample_id,
                    "video_name": video_path.name,
                    "dtw_distance": distance,
                    "monotonicity_violation_rate": mono,
                    "actual_features_shape": list(actual_feat.shape),
                }
            )
        except Exception as exc:  # noqa: BLE001 — 管线需吞错并记录以便恢复
            err = {
                "subset": subset,
                "video": video_path.name,
                "error": str(exc),
                "traceback": traceback.format_exc()[-2000:],
                "at": datetime.now(UTC).isoformat(),
            }
            progress.setdefault("failed", []).append(err)
            save_progress(progress_path, progress)
            print(f"[{subset}] 失败 {video_path.name}: {exc}")

    metadata = {
        "subset": subset,
        "ref_video": ref_video.name,
        "num_videos": len(videos),
        "num_samples": len(actual_videos),
        "completed_samples": len(done),
        "ref_features_shape": list(ref_features.shape),
        "mean_monotonicity_violation_rate": float(np.mean(mono_rates)) if mono_rates else None,
        "samples": samples_meta,
        "rel_ref_features": f"{subset}/ref_features.npy",
    }
    with open(subset_out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    progress.setdefault("subset_meta", {})[subset] = {
        "ref_video": ref_video.name,
        "completed": len(done),
        "expected": len(actual_videos),
    }
    save_progress(progress_path, progress)
    return metadata


def rebuild_global_index(out_dir: Path) -> dict:
    samples = []
    for subset_dir in sorted(out_dir.iterdir()):
        if not subset_dir.is_dir():
            continue
        meta_path = subset_dir / "metadata.json"
        if not meta_path.exists():
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        subset = meta["subset"]
        for s in meta.get("samples", []):
            sid = s.get("sample_id") or Path(s.get("video_name", "x.mp4")).stem
            rel = f"{subset}/{sid}"
            if (out_dir / rel / "alignment_vector.npy").exists():
                samples.append(
                    {
                        "subset": subset,
                        "sample_id": sid,
                        "rel_sample_dir": rel,
                        "rel_ref_features": f"{subset}/ref_features.npy",
                    }
                )
    index = {
        "num_samples": len(samples),
        "num_subsets": len({s["subset"] for s in samples}),
        "samples": samples,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    with open(out_dir / "global_index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="准备跨视频对齐训练数据（可恢复）")
    parser.add_argument(
        "--data0",
        type=str,
        default=str(ROOT / "data" / "raw" / "data0"),
        help="视频根目录（默认 symlink）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "data" / "processed"),
        help="处理后输出目录",
    )
    parser.add_argument(
        "--subsets",
        type=str,
        default=",".join(SUBSET_VIDEO_GLOBS.keys()),
        help="逗号分隔子集名",
    )
    parser.add_argument("--model", type=str, default=None, help="pose_landmarker.task 路径")
    parser.add_argument("--no-skip", action="store_true", help="强制重跑已完成样本")
    args = parser.parse_args()

    data0 = Path(args.data0)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model or default_pose_model_path(str(ROOT))
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"MediaPipe 模型不存在: {model_path}")

    progress_path = out_dir / "progress.json"
    progress = load_progress(progress_path)
    total_pairs = count_expected_pairs(data0)
    enrich_progress(progress, total_pairs=total_pairs)
    save_progress(progress_path, progress)

    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    for subset in subsets:
        rel = SUBSET_VIDEO_GLOBS.get(subset)
        if rel is None:
            # shoulder_press 可能直接在子集根或更深一层
            candidates = [data0 / subset]
            for c in candidates:
                vids = find_videos(c)
                if not vids:
                    # 搜索一层
                    for child in c.iterdir() if c.exists() else []:
                        if child.is_dir() and find_videos(child):
                            rel = str(child.relative_to(data0))
                            break
                else:
                    rel = subset
            if rel is None:
                print(f"跳过未知子集布局: {subset}")
                continue
        video_dir = data0 / rel
        if not video_dir.exists():
            print(f"目录不存在，跳过: {video_dir}")
            continue
        # shoulder_press: 视频可能在 shoulder_press/*.mp4 或子目录
        if not find_videos(video_dir):
            nested = [p for p in video_dir.rglob("*.mp4")]
            if nested:
                video_dir = nested[0].parent
                print(f"[{subset}] 使用嵌套目录 {video_dir}")

        print(f"\n===== 处理子集 {subset} @ {video_dir} =====")
        enrich_progress(progress, total_pairs=total_pairs, current_subset=subset)
        save_progress(progress_path, progress)
        process_subset(
            subset=subset,
            video_dir=video_dir,
            out_dir=out_dir,
            model_path=model_path,
            progress=progress,
            progress_path=progress_path,
            skip_existing=not args.no_skip,
        )

    index = rebuild_global_index(out_dir)
    claim = {
        "claim_id": "data.prepare.coverage",
        "claim": f"processed 样本数 {index['num_samples']}，子集数 {index['num_subsets']}",
        "command": "uv run python scripts/prepare_training_data.py",
        "result_path": "data/processed/global_index.json",
        "num_samples": index["num_samples"],
        "num_subsets": index["num_subsets"],
        "generated_at": datetime.now(UTC).isoformat(),
    }
    claim_path = ROOT / "results" / "claims" / "data_prepare_status.json"
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    with open(claim_path, "w", encoding="utf-8") as f:
        json.dump(claim, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"\n完成索引: {index['num_samples']} 样本 / {index['num_subsets']} 子集")
    print(f"进度: {progress_path}")
    print(f"claim: {claim_path}")


if __name__ == "__main__":
    main()
