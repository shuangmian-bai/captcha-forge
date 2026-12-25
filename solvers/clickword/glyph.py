"""点选文字（AJ-Captcha clickWord）：定位 wordList 里各文字的字形位置。

算法
    1) 彩色字叠在低饱和底图上 → saturation_mask 取高饱和掩膜；
    2) connected_boxes 得候选文字框；
    3) 把 wordList 的每个文字用多套中文字体、多字号、多角度渲染成字形模板，
       在饱和掩膜上做 NCC，取"模板中心落在候选框内"的最大分；
    4) 互异分配（每个框只能给一个字）取总分最大的排列 → 各框中心按 wordList 顺序输出。

输入
    image : 验证码底图（RGB）
    hints : {"wordList": ["渐","令","反"],
             "satThreshold": 90（可选，高饱和阈值）,
             "fonts": [[中文字体路径, ttc index], ...]（可选，补充字体）}
输出
    payload = {"points": [[x, y], ...]}（与 wordList 同序，像素坐标，整数）

依赖：numpy + Pillow + 系统中文字体（Noto CJK / 文泉驿 / AR PL / Droid 等候选路径，
找不到时可用 hints.fonts 指定）。实测 2026-12-26：真实站点 clickWord 3 字 3/3 命中。
"""

from __future__ import annotations

import itertools
import os
import time
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from core.imaging import connected_boxes, saturation_mask
from core.models import Candidate
from core.ncc import ncc_map
from core.registry import register_solver
from solvers.base import Solver, SolveRequest

_FONT_CANDIDATES: Tuple[Tuple[str, int], ...] = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", 2),
    ("/usr/share/fonts/truetype/arphic/uming.ttc", 0),
    ("/usr/share/fonts/truetype/arphic/ukai.ttc", 0),
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
    ("/System/Library/Fonts/PingFang.ttc", 0),
    ("C:/Windows/Fonts/msyh.ttc", 0),
    ("C:/Windows/Fonts/simhei.ttf", 0),
)
_SIZES: Tuple[int, ...] = tuple(range(20, 48, 4))  # 20..44
_ANGLES: Tuple[int, ...] = tuple(range(-36, 37, 9))  # -36..36
_MIN_AREA, _MAX_AREA = 150.0, 1300.0  # 候选框内饱和像素数
_MIN_SIDE, _MAX_SIDE = 12, 60
_MAX_CANDIDATES = 8


@lru_cache(maxsize=4)
def _default_fonts() -> Tuple[Tuple[str, int], ...]:
    return tuple((path, index) for path, index in _FONT_CANDIDATES if os.path.isfile(path))


@lru_cache(maxsize=4096)
def _render_glyph(ch: str, font_path: str, index: int, size: int, angle: int) -> Optional[np.ndarray]:
    """渲染单个字：黑底白字 → 裁墨迹框 → 旋转 → 轻微高斯，返回 float 模板。"""
    try:
        font = ImageFont.truetype(font_path, size, index=index)
    except OSError:
        return None
    canvas = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(canvas).text((size // 2, size // 4), ch, font=font, fill=255)
    arr = np.asarray(canvas, dtype=np.uint8)
    ys, xs = np.where(arr > 100)
    if ys.size == 0:
        return None
    glyph = Image.fromarray(arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
    if angle:
        glyph = glyph.rotate(angle, resample=Image.BILINEAR, expand=True)
    glyph = glyph.filter(ImageFilter.GaussianBlur(0.6))
    return np.asarray(glyph, dtype=np.float64)


def _fonts_from_hints(extra: object) -> List[Tuple[str, int]]:
    fonts = list(_default_fonts())
    if isinstance(extra, (list, tuple)):
        for item in extra:
            if isinstance(item, str):
                if os.path.isfile(item):
                    fonts.append((item, 0))
            elif isinstance(item, (list, tuple)) and item and os.path.isfile(str(item[0])):
                fonts.append((str(item[0]), int(item[1]) if len(item) > 1 else 0))
    return fonts


@register_solver
class ClickWordGlyphSolver(Solver):
    type_id = "clickword"
    key = "glyph"
    label = "字形模板匹配（点选文字）"
    description = (
        "高饱和掩膜找候选字框，用多套中文字体渲染 wordList 字形做多尺度/多角度 NCC，"
        "再做互异分配；适合 AJ-Captcha clickWord 这类彩色散字点选。"
    )
    VARIANTS = ("sat",)
    PRIORS = {"sat": 0.72}
    requires = ("image",)
    trainable = False
    output_hint = '{"points": [[120, 76], [154, 43], [234, 39]]}'

    def solve(self, request: SolveRequest) -> List[Candidate]:
        started = time.perf_counter()
        hints = request.options.hints or {}
        words = hints.get("wordList")
        if not isinstance(words, (list, tuple)) or not words:
            self.log.info("缺少 hints.wordList，clickWord 无法判断文字顺序")
            return []
        words = [str(word) for word in words]
        if len(words) > 6:
            self.log.info("wordList 超过 6 个，拒绝处理：%d", len(words))
            return []

        rgb = request.images["image"]
        threshold = int(hints.get("satThreshold", 90))
        mask = saturation_mask(rgb, threshold).astype(np.float64)
        if float(mask.sum()) < _MIN_AREA:
            self.log.info("高饱和像素过少（threshold=%s），无候选文字", threshold)
            return []

        boxes = connected_boxes(mask > 0, dilate_size=5)
        comps: List[Tuple[int, int, int, int]] = []
        for x0, y0, x1, y1 in boxes:
            area = float(mask[y0 : y1 + 1, x0 : x1 + 1].sum())
            if not (_MIN_AREA <= area <= _MAX_AREA):
                continue
            if not (_MIN_SIDE <= x1 - x0 + 1 <= _MAX_SIDE and _MIN_SIDE <= y1 - y0 + 1 <= _MAX_SIDE):
                continue
            comps.append((x0, y0, x1, y1))
        if len(comps) < len(words):
            self.log.info("候选框 %d 个，少于文字数 %d 个", len(comps), len(words))
            return []
        if len(comps) > _MAX_CANDIDATES:
            comps = sorted(comps, key=lambda b: -float(mask[b[1] : b[3] + 1, b[0] : b[2] + 1].sum()))[:_MAX_CANDIDATES]

        fonts = _fonts_from_hints(hints.get("fonts"))
        if not fonts:
            self.log.info("没有可用的中文字体（可用 hints.fonts 指定）")
            return []

        height, width = mask.shape
        scores = np.zeros((len(words), len(comps)), dtype=np.float64)
        for wi, ch in enumerate(words):
            for font_path, index in fonts:
                for size in _SIZES:
                    if size * 2 >= min(height, width):
                        continue
                    for angle in _ANGLES:
                        template = _render_glyph(ch, font_path, index, size, angle)
                        if template is None:
                            continue
                        th, tw = template.shape
                        if th > height or tw > width:
                            continue
                        nmap = ncc_map(mask, template)
                        for ci, (x0, y0, x1, y1) in enumerate(comps):
                            xs0 = max(0, x0 - tw // 2)
                            xs1 = min(nmap.shape[1], x1 - tw // 2 + 1)
                            ys0 = max(0, y0 - th // 2)
                            ys1 = min(nmap.shape[0], y1 - th // 2 + 1)
                            if xs1 <= xs0 or ys1 <= ys0:
                                continue
                            value = float(nmap[ys0:ys1, xs0:xs1].max())
                            if value > scores[wi, ci]:
                                scores[wi, ci] = value

        best_perm: Optional[Sequence[int]] = None
        best_total = -1e9
        for perm in itertools.permutations(range(len(comps)), len(words)):
            total = sum(float(scores[i, perm[i]]) for i in range(len(words)))
            if total > best_total:
                best_total = total
                best_perm = perm
        if best_perm is None:
            return []

        chosen = [comps[i] for i in best_perm]
        points = [[int(round((x0 + x1) / 2.0)), int(round((y0 + y1) / 2.0))] for x0, y0, x1, y1 in chosen]
        word_scores = [round(float(scores[i, best_perm[i]]), 4) for i in range(len(words))]
        mean_score = float(np.mean(word_scores)) if word_scores else 0.0
        elapsed = (time.perf_counter() - started) * 1000.0
        return [
            Candidate(
                payload={"points": points},
                score=float(np.clip(mean_score, 0.0, 0.98)),
                solver_id=self.id,
                variant=self.variant,
                prior=self.weight,
                detail={
                    "boxes": [list(box) for box in chosen],
                    "wordList": words,
                    "word_scores": word_scores,
                    "candidates": len(comps),
                    "satThreshold": threshold,
                    "image_size": [int(width), int(height)],
                },
                elapsed_ms=elapsed,
            )
        ]
