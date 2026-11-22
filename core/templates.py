"""字符模板库：按标签存多个特征原型，识别时取同标签最大余弦相似度。

为什么是"原型集合"而不是"标签均值"：
    同一字符在不同字体/粗细/旋转下差异很大，均值会得到一个谁都不像的中间态；
    保留多个原型等于一个廉价的最近邻分类器，训练与推理都不需要深度学习框架。
每个标签的原型数有上限（默认 12），训练时用贪心去重控制，避免某个标签样本多就压倒别人。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from core.charseg import FEAT_DIM


class TemplatePack:
    """不可变模板库；load 后只读，训练产出新实例。"""

    def __init__(self, labels: Sequence[str], feats: np.ndarray, meta: Dict) -> None:
        if feats.ndim != 2:
            raise ValueError("feats 必须是二维数组")
        if feats.shape[0] != len(labels):
            raise ValueError("labels 与 feats 数量不一致")
        if feats.shape[1] != FEAT_DIM:
            raise ValueError(f"特征维度应为 {FEAT_DIM}，实际 {feats.shape[1]}")
        self.labels = list(labels)
        self.feats = np.asarray(feats, dtype=np.float32)
        self.meta = dict(meta)
        uniq = sorted(set(self.labels))
        self.index: Dict[str, int] = {label: i for i, label in enumerate(uniq)}
        self.label_matrix = np.zeros((len(self.labels), len(uniq)), dtype=np.float32)
        for row, label in enumerate(self.labels):
            self.label_matrix[row, self.index[label]] = 1.0

    @property
    def classes(self) -> List[str]:
        return list(self.index.keys())

    @property
    def size(self) -> int:
        return len(self.labels)

    def predict(self, feat: np.ndarray) -> Tuple[str, float]:
        label, score, _ = self.predict_topk(feat, k=1)[0]
        return label, score

    def predict_topk(self, feat: np.ndarray, k: int = 3) -> List[Tuple[str, float, int]]:
        """返回 [(label, similarity, prototype_index)]，按相似度降序。"""
        if self.size == 0:
            return []
        vector = np.asarray(feat, dtype=np.float32).ravel()
        sims = self.feats @ vector
        order = np.argsort(-sims)[: max(1, min(k, self.size))]
        return [(self.labels[i], float(sims[i]), int(i)) for i in order]

    def to_bytes(self) -> bytes:
        """序列化成 npz 字节流，供训练产物统一落盘（不产生中间文件）。"""
        import io

        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            labels=np.asarray(self.labels, dtype="<U8"),
            feats=self.feats.astype(np.float32),
            meta=np.asarray(json.dumps(self.meta, ensure_ascii=False)),
        )
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> "TemplatePack":
        import io

        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            labels = [str(item) for item in data["labels"]]
            feats = np.asarray(data["feats"], dtype=np.float32)
            meta = json.loads(str(data["meta"]))
        return cls(labels, feats, meta)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            labels=np.asarray(self.labels, dtype="<U8"),
            feats=self.feats.astype(np.float32),
            meta=np.asarray(json.dumps(self.meta, ensure_ascii=False)),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "TemplatePack":
        with np.load(path, allow_pickle=False) as data:
            labels = [str(item) for item in data["labels"]]
            feats = np.asarray(data["feats"], dtype=np.float32)
            meta = json.loads(str(data["meta"]))
        return cls(labels, feats, meta)


def dedupe_prototypes(
    labels: Iterable[str],
    feats: np.ndarray,
    max_per_label: int = 12,
    merge_similarity: float = 0.985,
) -> Tuple[List[str], np.ndarray]:
    """贪心去重：同标签内相似度超阈值的原型只留第一个。

    目的：样本量大的标签不至于在投票里压倒其他标签，模型文件也保持很小。
    """
    labels = list(labels)
    buckets: Dict[str, List[np.ndarray]] = {}
    for label, feat in zip(labels, feats):
        buckets.setdefault(label, []).append(np.asarray(feat, dtype=np.float32))
    out_labels: List[str] = []
    out_feats: List[np.ndarray] = []
    for label in sorted(buckets):
        kept: List[np.ndarray] = []
        for feat in buckets[label]:
            if len(kept) >= max_per_label:
                break
            if kept:
                sims = np.asarray(kept, dtype=np.float32) @ feat
                if float(sims.max()) >= merge_similarity:
                    continue
            kept.append(feat)
        for feat in kept:
            out_labels.append(label)
            out_feats.append(feat)
    if not out_feats:
        return [], np.zeros((0, FEAT_DIM), dtype=np.float32)
    return out_labels, np.stack(out_feats).astype(np.float32)
