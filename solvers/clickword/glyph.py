"""点选文字（AJ-Captcha clickWord）：定位 wordList 里各文字的字形位置。

算法（2026-12-26 两版合并）
    1) 取候选字框：
       - 首选「实色连通域」：字符是纯色平涂，按出现次数靠前的精确颜色（默认 count>=100）
         取掩膜 → connected_boxes → 面积/边长过滤；这招在彩色底图上仍然有效；
       - 实色候选不足 len(wordList) 时退回「高饱和掩膜 + 连通域」（saturation_mask），
         并把两者按框重叠去重合并。
    2) 对每个候选框的掩膜裁剪做字形匹配：把 wordList 的每个文字用多套中文字体、
       多字号、多角度渲染成字形模板，在候选框掩膜内做 NCC，取最大分。
    3) 互异分配（每个框只给一个字）取总分最大的排列；候选框过多时先按每框最高分裁到
       len(words)+3 个，避免排列爆炸。
    4) 各框中心按 wordList 顺序输出。

输入
    image : 验证码底图（RGB）
    hints : {"wordList": ["渐","令","反"],
             "satThreshold": 90（可选，高饱和阈值）,
             "fonts": [[中文字体路径, ttc index], ...]（可选，补充字体）}
输出
    payload = {"points": [[x, y], ...]}（与 wordList 同序，像素坐标，整数）

依赖：numpy + Pillow + 系统中文字体（Noto CJK / 文泉驿 / AR PL / Droid 等候选路径，
找不到时可用 hints.fonts 指定）。实测：真实站点 clickWord 校验通过。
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


_SOLID_MIN_AREA, _SOLID_MAX_AREA = 150.0, 700.0
_SOLID_MIN_SIDE, _SOLID_MAX_SIDE = 12, 55


def _solid_candidates(rgb: np.ndarray, min_count: int = 100) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """实色连通域候选：字符是纯色平涂，精确颜色出现次数靠前的色块往往就是字。

    返回 [(bbox, mask_crop_float), ...]；bbox 为 (x0, y0, x1, y1)，mask_crop 与 bbox 等大。
    """
    if rgb.ndim != 3:
        return []
    pixels = rgb[..., :3]
    flat = pixels.reshape(-1, 3)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1]
    out: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
    seen = set()
    for idx in order[:60]:
        if int(counts[idx]) < int(min_count):
            break
        color = colors[idx]
        mask = np.all(pixels == color, axis=2)
        for x0, y0, x1, y1 in connected_boxes(mask, dilate_size=5):
            crop = mask[y0 : y1 + 1, x0 : x1 + 1]
            area = float(crop.sum())
            width, height = x1 - x0 + 1, y1 - y0 + 1
            if not (_SOLID_MIN_AREA <= area <= _SOLID_MAX_AREA):
                continue
            if not (_SOLID_MIN_SIDE <= width <= _SOLID_MAX_SIDE and _SOLID_MIN_SIDE <= height <= _SOLID_MAX_SIDE):
                continue
            key = (x0 // 4, y0 // 4, x1 // 4, y1 // 4)
            if key in seen:
                continue
            seen.add(key)
            out.append(((x0, y0, x1, y1), crop.astype(np.float64)))
    return out


def _sat_candidates(rgb: np.ndarray, threshold: int = 90) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """高饱和色块候选（原方案）：适合彩色字叠在低饱和渐变底图上的情况。"""
    mask = saturation_mask(rgb, threshold)
    out: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
    for x0, y0, x1, y1 in connected_boxes(mask, dilate_size=5):
        crop = mask[y0 : y1 + 1, x0 : x1 + 1]
        area = float(crop.sum())
        width, height = x1 - x0 + 1, y1 - y0 + 1
        if not (_MIN_AREA <= area <= _MAX_AREA):
            continue
        if not (_MIN_SIDE <= width <= _MAX_SIDE and _MIN_SIDE <= height <= _MAX_SIDE):
            continue
        out.append(((x0, y0, x1, y1), crop.astype(np.float64)))
    return out


def _overlaps(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 < ix0 or iy1 < iy0:
        return False
    inter = (ix1 - ix0 + 1) * (iy1 - iy0 + 1)
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return inter >= 0.5 * min(area_a, area_b)


@register_solver
class ClickWordGlyphSolver(Solver):
    type_id = "clickword"
    key = "glyph"
    label = "字形模板匹配（点选文字）"
    description = (
        "实色连通域（不足时高饱和掩膜兜底合并）找候选字框，用多套中文字体渲染 wordList 字形做"
        "多尺度/多角度 NCC，再做互异分配；适合 AJ-Captcha clickWord 这类彩色散字点选。"
    )
    VARIANTS = ("auto",)
    PRIORS = {"auto": 0.72}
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
        solid = _solid_candidates(rgb)
        if len(solid) >= len(words):
            candidates, source = solid, "solid"
        else:
            sat = _sat_candidates(rgb, int(hints.get("satThreshold", 90)))
            if not solid:
                candidates, source = sat, "sat"
            else:
                candidates, source = list(solid), "union"
                for item in sat:
                    if not any(_overlaps(item[0], chosen[0]) for chosen in candidates):
                        candidates.append(item)
        if len(candidates) < len(words):
            self.log.info("候选框 %d 个，少于文字数 %d 个（source=%s）", len(candidates), len(words), source)
            return []

        fonts = _fonts_from_hints(hints.get("fonts"))
        if not fonts:
            self.log.info("没有可用的中文字体（可用 hints.fonts 指定）")
            return []

        scores = np.zeros((len(words), len(candidates)), dtype=np.float64)
        for wi, ch in enumerate(words):
            for font_path, index in fonts:
                for size in _SIZES:
                    for angle in _ANGLES:
                        template = _render_glyph(ch, font_path, index, size, angle)
                        if template is None:
                            continue
                        th, tw = template.shape
                        for ci, (_, crop) in enumerate(candidates):
                            if th > crop.shape[0] or tw > crop.shape[1]:
                                continue
                            value = float(ncc_map(crop, template).max())
                            if value > scores[wi, ci]:
                                scores[wi, ci] = value

        if len(candidates) > len(words) + 3:
            best_per_candidate = scores.max(axis=0)
            keep = sorted(int(i) for i in np.argsort(best_per_candidate)[::-1][: len(words) + 3])
            scores = scores[:, keep]
            candidates = [candidates[i] for i in keep]

        best_perm: Optional[Sequence[int]] = None
        best_total = -1e9
        for perm in itertools.permutations(range(len(candidates)), len(words)):
            total = sum(float(scores[i, perm[i]]) for i in range(len(words)))
            if total > best_total:
                best_total = total
                best_perm = perm
        if best_perm is None:
            return []

        chosen = [candidates[i] for i in best_perm]
        points = [[int(round((box[0] + box[2]) / 2.0)), int(round((box[1] + box[3]) / 2.0))] for box, _ in chosen]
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
                    "boxes": [list(box) for box, _ in chosen],
                    "wordList": words,
                    "word_scores": word_scores,
                    "candidates": len(candidates),
                    "source": source,
                    "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
                },
                elapsed_ms=elapsed,
            )
        ]
