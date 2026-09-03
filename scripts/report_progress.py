#!/usr/bin/env python3
"""人类可读的 data prepare 进度摘要（读 progress.json + 可选 prepare.log）。"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROGRESS = ROOT / "data" / "processed" / "progress.json"
DEFAULT_DATA0 = ROOT / "data" / "raw" / "data0"

SUBSET_VIDEO_GLOBS = {
    "bench_press1": "bench_press1/bench_press",
    "bench_press2": "bench_press2/bench_press",
    "bench_press3": "bench_press3/bench_press",
    "shoulder_press": "shoulder_press/shoulder_press",
    "squat1": "squat1/12月22日",
    "squat2": "squat2/squat",
    "squat3": "squat3/squat3",
}


def expected_pairs(data0: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for subset, rel in SUBSET_VIDEO_GLOBS.items():
        d = data0 / rel
        n = len(list(d.glob("*.mp4"))) if d.exists() else 0
        out[subset] = max(0, n - 1)
    return out


def load_progress(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def completed_count(progress: dict) -> int:
    if "completed_pairs" in progress:
        return int(progress["completed_pairs"])
    return sum(len(v) for v in progress.get("completed", {}).values())


def total_count(progress: dict, per_subset: dict[str, int]) -> int:
    if progress.get("total_pairs"):
        return int(progress["total_pairs"])
    return sum(per_subset.values())


def parse_log_tail(log_path: Path, n: int = 5) -> list[str]:
    if not log_path.exists():
        return []
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    return lines[-n:]


def eta_seconds(completed: int, total: int, progress: dict) -> float | None:
    if completed <= 0 or completed >= total:
        return None
    started = progress.get("started_at") or progress.get("updated_at")
    updated = progress.get("last_updated") or progress.get("updated_at")
    if not started or not updated:
        return None
    try:
        t0 = datetime.fromisoformat(started.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(updated.replace("Z", "+00:00"))
    except ValueError:
        return None
    elapsed = (t1 - t0).total_seconds()
    if elapsed <= 0:
        return None
    rate = completed / elapsed
    if rate <= 0:
        return None
    return (total - completed) / rate


def format_duration(sec: float | None) -> str:
    if sec is None:
        return "未知（样本过少或无时间戳）"
    if sec < 60:
        return f"约 {sec:.0f} 秒"
    if sec < 3600:
        return f"约 {sec / 60:.1f} 分钟"
    return f"约 {sec / 3600:.1f} 小时"


def main() -> None:
    parser = argparse.ArgumentParser(description="汇报 prepare 进度")
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS)
    parser.add_argument("--data0", type=Path, default=DEFAULT_DATA0)
    parser.add_argument("--log", type=Path, default=ROOT / "results" / "prepare.log")
    args = parser.parse_args()

    per_subset = expected_pairs(args.data0)
    progress = load_progress(args.progress)
    completed = completed_count(progress)
    total = total_count(progress, per_subset)
    pct = (100.0 * completed / total) if total else 0.0
    current = progress.get("current_subset") or "（未记录）"
    last = progress.get("last_updated") or progress.get("updated_at") or "—"
    errors = progress.get("errors") or progress.get("failed") or []

    print("=== cross-video-pose-alignment · prepare 进度 ===")
    print(f"完成: {completed} / {total} 对 ({pct:.1f}%)")
    print(f"当前子集: {current}")
    print(f"最后更新: {last}")
    print(f"预计剩余: {format_duration(eta_seconds(completed, total, progress))}")
    print("\n各子集 (已完成 / 预期):")
    done_map = progress.get("completed", {})
    for subset in SUBSET_VIDEO_GLOBS:
        exp = per_subset.get(subset, 0)
        done = len(done_map.get(subset, []))
        mark = "OK" if exp and done >= exp else (">" if done else " ")
        print(f"  [{mark}] {subset}: {done}/{exp}")

    if errors:
        print("\n最近错误 (最多 3 条):")
        for err in errors[-3:]:
            if isinstance(err, dict):
                print(
                    f"  - [{err.get('subset', '?')}] {err.get('video', '?')}: {err.get('error', '?')[:120]}"
                )
            else:
                print(f"  - {err}")
    else:
        print("\n最近错误: 无")

    tail = parse_log_tail(args.log, 3)
    if tail:
        print("\nprepare.log 末尾:")
        for ln in tail:
            if len(ln) > 120:
                ln = ln[:117] + "..."
            print(f"  {ln}")

    print(f"\n文件: {args.progress}")


if __name__ == "__main__":
    main()
