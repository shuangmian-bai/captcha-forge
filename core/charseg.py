"""字符切分与单字特征。

切分策略：垂直投影找列空白 → 得到字符块 → 宽块按中位宽度等分（粘连字兜底）。
特征：等比缩放 + 居中到方形画布 → 16x16 灰度密度 → L2 归一化。

为什么不用连通域/轮廓：验证码字符常被干扰线连成一片，连通域会把整串当一个字；
垂直投影 + 宽度中位数对"字间有 1px 空白"的常见样本更稳。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

FEAT_SIZE = (16, 16)
FEAT_DIM = FEAT_SIZE[0] * FEAT_SIZE[1]


@dataclass(frozen=True)
class CharBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def to_list(self) -> List[int]:
        return [int(self.x0), int(self.y0), int(self.x1), int(self.y1)]


def _runs(active: np.ndarray) -> List[Tuple[int, int]]:
    """布尔序列里连续 True 的区间，返回 [start, end) 列表。"""
    runs: List[Tuple[int, int]] = []
    start = None
    for index, flag in enumerate(active.tolist()):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(active)))
    return runs


def _split_wide(boxes: Sequence[CharBox], mask: np.ndarray, ratio: float = 1.6) -> List[CharBox]:
    """按中位宽度切宽块：处理两字粘连成一个块的情况。"""
    widths = [box.width for box in boxes if box.width > 0]
    if len(widths) < 2:
        return list(boxes)
    median = float(np.median(widths))
    if median <= 0:
        return list(boxes)
    result: List[CharBox] = []
    for box in boxes:
        parts = int(round(box.width / median))
        if box.width > ratio * median and parts >= 2:
            step = box.width / parts
            for index in range(parts):
                x0 = box.x0 + int(round(index * step))
                x1 = box.x0 + int(round((index + 1) * step))
                sliced = mask[box.y0 : box.y1, x0:x1]
                rows = np.where(sliced.sum(axis=1) > 0)[0]
                if rows.size == 0:
                    continue
                result.append(CharBox(x0, box.y0 + int(rows[0]), x1, box.y0 + int(rows[-1]) + 1))
        else:
            result.append(box)
    return result


def segment(
    mask: np.ndarray,
    min_height: int = 2,
    min_ink: int = 4,
    min_width: int = 2,
    column_ratio: float = 0.02,
    strip_ratio: float = 0.28,
) -> List[CharBox]:
    """把墨迹掩膜切成从左到右的字符块。

    参数取舍（决定 "3-2" 这种带横杠的算式能不能切开）
        column_ratio 取 0.02 而不是 0.06：减号/等号每列只有 2 个墨点，
        阈值按高度 6% 算（44px 高 → 3）会把它整列判成背景，字符直接消失；
        strip_ratio 是"矮条"过滤：高度不足最高字符 28% 且宽高比小于 1.2 的块
        判为噪点（减号/等号是又矮又宽，会被保留；方形噪点是又矮又方，会被丢掉）。
    """
    if mask.ndim != 2 or mask.size == 0:
        return []
    height, width = mask.shape
    col_ink = mask.sum(axis=0)
    # 列阈值随高度缩放：整体字越高，允许的单列墨点越多
    threshold = max(1, int(round(height * column_ratio)))
    boxes: List[CharBox] = []
    for x0, x1 in _runs(col_ink > threshold):
        if x1 - x0 < min_width:
            continue
        block = mask[:, x0:x1]
        rows = np.where(block.sum(axis=1) > 0)[0]
        if rows.size == 0:
            continue
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        if y1 - y0 < min_height:
            continue
        if int(block[y0:y1, :].sum()) < min_ink:
            continue
        boxes.append(CharBox(x0, y0, x1, y1))
    boxes = _split_wide(boxes, mask)
    if boxes:
        tallest = max(box.height for box in boxes)
        boxes = [
            box
            for box in boxes
            if not (box.height < strip_ratio * tallest and box.width < 1.2 * box.height)
        ]
    boxes = [box for box in boxes if box.height >= min_height]
    # 从左到右，保证拼字符串与阅读顺序一致
    boxes.sort(key=lambda box: box.x0)
    return boxes


def char_feature(mask: np.ndarray, box: CharBox, size: Tuple[int, int] = FEAT_SIZE) -> np.ndarray:
    """单字特征向量（已 L2 归一化，可直接与模板做点积=余弦相似度）。"""
    patch = mask[box.y0 : box.y1, box.x0 : box.x1]
    if patch.size == 0:
        return np.zeros(size[0] * size[1], dtype=np.float32)
    h, w = patch.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    canvas[oy : oy + h, ox : ox + w] = patch.astype(np.uint8) * 255
    resized = Image.fromarray(canvas).resize(size, Image.BILINEAR)
    feat = np.asarray(resized, dtype=np.float32).ravel() / 255.0
    norm = float(np.linalg.norm(feat))
    return feat / norm if norm > 1e-9 else feat


def extract(mask: np.ndarray) -> Tuple[List[CharBox], np.ndarray]:
    """切分并提取全部字符特征；返回 (boxes, feats[N, FEAT_DIM])。"""
    boxes = segment(mask)
    if not boxes:
        return [], np.zeros((0, FEAT_DIM), dtype=np.float32)
    feats = np.stack([char_feature(mask, box) for box in boxes])
    return boxes, feats
