"""滑块拼图（拼块式滑块，AJ-Captcha blockPuzzle 形态）：用拼图块轮廓对齐底图缺口。

输入
    image：带缺口的底图（RGB）。缺口内部通常很暗，边缘有一圈高亮白线；
    piece：拼图块（RGBA PNG）。透明区域是空白，不透明处是块本体；
           拼图竖条与底图等高，块在竖条内的纵向位置即缺口纵向位置。

为什么不能只按"最黑处"找：暗色照片里大片背景和缺口一样黑，列均值会被
带偏。实测该形态的可靠信号是**块内边界 ≈ 底图的纯白高亮边线**（稳定 >=250），
所以主变体 white 用"边界落在白线上的比例"；dark 变体退化为"外亮内暗"对比度，
用于边线被压缩/颜色不纯的变形图。

输出契约
    payload = {"x": <int>}：拼图竖条左边缘在底图里的像素列，即前端拖动距离。
"""

from __future__ import annotations

import time
from typing import List, Tuple

import numpy as np

from core.imaging import alpha_mask, build_gray, mask_boundary
from core.models import Candidate
from core.registry import register_solver
from solvers.base import Solver, SolveRequest

_WHITE = 250  # 高亮边线像素阈值：实测命中位置边界均为 255
_ALPHA = 60  # alpha > 60 视为块本体（滤掉抗锯齿边缘）


def _prepare_piece(piece: np.ndarray) -> Tuple[np.ndarray, int, int] | None:
    """裁出拼图块的竖向包围带：返回 (掩膜, y0, y1)；无 alpha/空掩膜返回 None。"""
    mask = alpha_mask(piece, _ALPHA)
    if mask is None or not mask.any():
        return None
    rows = np.where(mask.any(axis=1))[0]
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    return mask[y0:y1], y0, y1


def _match_profile(gray: np.ndarray, band: np.ndarray, y0: int, y1: int) -> Tuple[np.ndarray, np.ndarray]:
    """对每个候选列 x 计算 (白边命中率, 边界-内部灰度对比)。"""
    boundary = mask_boundary(band)
    inner = band & ~boundary
    height, width = gray.shape
    _, piece_width = band.shape
    white_frac = np.zeros(width - piece_width + 1, dtype=np.float64)
    contrast = np.zeros(width - piece_width + 1, dtype=np.float64)
    for x in range(white_frac.size):
        sub = gray[y0:y1, x : x + piece_width]
        white_frac[x] = float((sub[boundary] >= _WHITE).mean())
        contrast[x] = float(sub[boundary].mean() - sub[inner].mean())
    return white_frac, contrast


@register_solver
class SliderBlockSolver(Solver):
    type_id = "slider"
    key = "block"
    label = "拼图滑块·轮廓对齐"
    description = (
        "拼图块 alpha 轮廓对齐底图缺口：white 变体找拼块内边界落在纯白高亮线上的位置，"
        "dark 变体按边界比内部亮的对比度兜底；输出底图中的缺口横坐标。"
    )
    VARIANTS = ("white", "dark")
    PRIORS = {"white": 0.88, "dark": 0.72}
    requires = ("image", "piece")
    trainable = False
    output_hint = '{"x": 176}'

    def solve(self, request: SolveRequest) -> List[Candidate]:
        started = time.perf_counter()
        piece = request.images["piece"]
        prepared = _prepare_piece(piece)
        if prepared is None:
            self.log.info("拼图块缺少 alpha 通道或全透明，跳过")
            return []
        band, y0, y1 = prepared
        raw = request.images["image"]
        if raw.shape[0] != piece.shape[0]:
            self.log.info("拼图块竖条高度与底图不一致：%s vs %s", piece.shape[:2], raw.shape[:2])
            return []
        if band.shape[1] > raw.shape[1]:
            self.log.info("拼图块宽于底图：%s vs %s", band.shape[1], raw.shape[1])
            return []

        gray = build_gray(raw, "gray").astype(np.float64)
        white_frac, contrast = _match_profile(gray, band, y0, y1)

        if self.variant == "white":
            index = int(np.argmax(white_frac * 1000.0 + contrast))
            score = float(np.clip(0.55 + 0.40 * white_frac[index] + 0.04 * max(0.0, contrast[index]) / 255.0, 0.0, 0.98))
            detail = {
                "white_frac": round(float(white_frac[index]), 4),
                "contrast": round(float(contrast[index]), 2),
            }
        else:
            index = int(np.argmax(contrast))
            score = float(np.clip(0.30 + 0.60 * max(0.0, contrast[index]) / 255.0, 0.0, 0.90))
            detail = {
                "white_frac": round(float(white_frac[index]), 4),
                "contrast": round(float(contrast[index]), 2),
                "fallback": True,
            }

        elapsed = (time.perf_counter() - started) * 1000.0
        detail.update(
            {
                "search_range": [0, int(white_frac.size) - 1],
                "piece_band": [int(band.shape[0]), int(band.shape[1])],
                "image_size": [int(gray.shape[1]), int(gray.shape[0])],
            }
        )
        return [
            Candidate(
                payload={"x": int(index)},
                score=score,
                solver_id=self.id,
                variant=self.variant,
                prior=self.weight,
                detail=detail,
                elapsed_ms=elapsed,
            )
        ]
