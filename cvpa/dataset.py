"""多子集对齐数据集与 LOSO 划分。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cvpa import FEATURE_DIM


class MultiSubsetAlignmentDataset(Dataset):
    """读取 data/processed 下各子集样本。

    期望结构::
        processed/
          global_index.json
          <subset>/
            ref_features.npy
            metadata.json
            <sample_id>/
              actual_features.npy
              alignment_vector.npy
    """

    def __init__(
        self,
        processed_dir: str | Path,
        subset_filter: set[str] | None = None,
        max_seq_len: int = 500,
    ):
        self.processed_dir = Path(processed_dir)
        self.max_seq_len = max_seq_len
        index_path = self.processed_dir / "global_index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"缺少全局索引: {index_path}")

        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)

        self.records: list[dict] = []
        self.ref_cache: dict[str, np.ndarray] = {}

        for item in index.get("samples", []):
            subset = item["subset"]
            if subset_filter is not None and subset not in subset_filter:
                continue
            sample_dir = self.processed_dir / item["rel_sample_dir"]
            if not (sample_dir / "actual_features.npy").exists():
                continue
            self.records.append(
                {
                    "subset": subset,
                    "sample_id": item["sample_id"],
                    "sample_dir": sample_dir,
                    "ref_rel": item["rel_ref_features"],
                }
            )

    def subsets(self) -> list[str]:
        return sorted({r["subset"] for r in self.records})

    def indices_for_subset(self, subset: str) -> list[int]:
        return [i for i, r in enumerate(self.records) if r["subset"] == subset]

    def indices_excluding(self, subset: str) -> list[int]:
        return [i for i, r in enumerate(self.records) if r["subset"] != subset]

    def __len__(self) -> int:
        return len(self.records)

    def _load_ref(self, rel: str) -> np.ndarray:
        if rel not in self.ref_cache:
            path = self.processed_dir / rel
            self.ref_cache[rel] = np.load(path)
        return self.ref_cache[rel]

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        actual = np.load(rec["sample_dir"] / "actual_features.npy").astype(np.float32)
        alignment = np.load(rec["sample_dir"] / "alignment_vector.npy").astype(np.int64)
        ref = self._load_ref(rec["ref_rel"]).astype(np.float32)

        if actual.shape[-1] != FEATURE_DIM:
            raise ValueError(
                f"特征维不一致: got {actual.shape[-1]}, expected {FEATURE_DIM} @ {rec['sample_dir']}"
            )

        actual_len = min(len(actual), self.max_seq_len)
        ref_len = min(len(ref), self.max_seq_len)
        actual = actual[:actual_len]
        alignment = alignment[:actual_len]
        ref = ref[:ref_len]

        actual_padded = np.zeros((self.max_seq_len, FEATURE_DIM), dtype=np.float32)
        actual_padded[:actual_len] = actual
        ref_padded = np.zeros((self.max_seq_len, FEATURE_DIM), dtype=np.float32)
        ref_padded[:ref_len] = ref
        alignment_padded = np.zeros(self.max_seq_len, dtype=np.int64)
        alignment_padded[:actual_len] = alignment
        alignment_norm = alignment_padded.astype(np.float32) / max(ref_len - 1, 1)

        return {
            "actual_features": torch.from_numpy(actual_padded),
            "ref_features": torch.from_numpy(ref_padded),
            "alignment": torch.from_numpy(alignment_padded),
            "alignment_normalized": torch.from_numpy(alignment_norm),
            "actual_len": actual_len,
            "ref_len": ref_len,
            "subset": rec["subset"],
            "sample_id": rec["sample_id"],
        }
