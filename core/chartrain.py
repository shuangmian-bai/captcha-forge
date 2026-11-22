"""字符模板训练内核：把"图 → 文本"的标注样本变成模板库，并给出留出集指标。

训练口径（写进 docs/设计文档 的是同一套）
    - 变体决定特征：同一个字符在 median3+otsu 与 mean3+adaptive 下切出来的
      形状不同，因此**每个变体单独训练一份子模**，不能共用；
    - 切分数与标签长度不一致的样本直接跳过并计数（宁缺毋滥，错对齐会污染模板）；
    - 留出集按固定间隔抽取（每 5 条取 1 条），指标可复现；
    - 模板去重后每类最多 12 个原型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.charseg import CharBox, extract
from core.imaging import build_mask
from core.templates import TemplatePack, dedupe_prototypes


@dataclass
class TrainSample:
    image: np.ndarray
    label: str
    meta: Dict = field(default_factory=dict)


@dataclass
class ReadResult:
    text: str
    char_scores: List[float]
    details: List[Dict]
    boxes: List[CharBox]


def read_mask(pack: TemplatePack, mask: np.ndarray, topk: int = 2) -> ReadResult:
    """用模板库读一张掩膜：返回文本、每字置信度与调试明细。"""
    boxes, feats = extract(mask)
    if not boxes:
        return ReadResult("", [], [], [])
    chars: List[str] = []
    scores: List[float] = []
    details: List[Dict] = []
    for box, feat in zip(boxes, feats):
        ranked = pack.predict_topk(feat, k=topk)
        if not ranked:
            return ReadResult("", [], [], [])
        label, score = ranked[0][0], ranked[0][1]
        chars.append(label)
        scores.append(float(score))
        details.append(
            {
                "char": label,
                "score": round(float(score), 4),
                "alternatives": [{"char": item[0], "score": round(item[1], 4)} for item in ranked[1:]],
                "box": box.to_list(),
            }
        )
    return ReadResult("".join(chars), scores, details, boxes)


def _label_chars(label: str) -> List[str]:
    return [ch for ch in (label or "") if not ch.isspace()]


def train_char_pack(
    samples: Sequence[TrainSample],
    variant: str,
    max_prototypes: int = 12,
    eval_every: int = 5,
) -> Tuple[TemplatePack, Dict]:
    """训练模板库；返回 (pack, metrics)。样本不足时抛 ValueError。"""
    if not samples:
        raise ValueError("数据集为空")
    train_labels: List[str] = []
    train_feats: List[np.ndarray] = []
    skipped_alignment = 0
    skipped_empty = 0
    eval_samples: List[TrainSample] = []
    for index, sample in enumerate(samples):
        if eval_every > 0 and index % eval_every == 0:
            eval_samples.append(sample)
            continue
        chars = _label_chars(sample.label)
        if not chars:
            skipped_empty += 1
            continue
        mask = build_mask(sample.image, variant)
        boxes, feats = extract(mask)
        if len(boxes) != len(chars):
            skipped_alignment += 1
            continue
        for char, feat in zip(chars, feats):
            train_labels.append(char)
            train_feats.append(feat)
    if not train_feats:
        raise ValueError("没有可用于训练的样本（切分数与标签长度全都不一致）")
    labels, feats = dedupe_prototypes(train_labels, np.stack(train_feats), max_prototypes)
    pack = TemplatePack(
        labels,
        feats,
        {
            "variant": variant,
            "classes": sorted(set(labels)),
            "prototypes": len(labels),
            "train_samples": len(samples) - len(eval_samples) - skipped_alignment - skipped_empty,
        },
    )
    metrics = evaluate_pack(pack, eval_samples, variant)
    metrics.update(
        {
            "train_samples": len(samples) - len(eval_samples),
            "eval_samples": len(eval_samples),
            "skipped_alignment": skipped_alignment,
            "skipped_empty": skipped_empty,
            "prototypes": len(labels),
            "variant": variant,
        }
    )
    return pack, metrics


def evaluate_pack(pack: TemplatePack, samples: Sequence[TrainSample], variant: str) -> Dict:
    """留出集评估：整串命中率 + 单字命中率。"""
    total = 0
    string_hits = 0
    char_total = 0
    char_hits = 0
    for sample in samples:
        chars = _label_chars(sample.label)
        if not chars:
            continue
        total += 1
        mask = build_mask(sample.image, variant)
        result = read_mask(pack, mask)
        expected = "".join(chars)
        if result.text == expected:
            string_hits += 1
        char_total += max(len(expected), len(result.text))
        char_hits += sum(1 for a, b in zip(expected, result.text) if a == b)
        char_total += abs(len(expected) - len(result.text)) if len(expected) != len(result.text) else 0
    return {
        "string_accuracy": round(string_hits / total, 4) if total else None,
        "char_accuracy": round(char_hits / char_total, 4) if char_total else None,
        "eval_checked": total,
    }
