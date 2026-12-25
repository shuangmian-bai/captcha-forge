"""测试用图像构造：不依赖真实样本，形状与验证码一致即可验证算法链路。"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def noise_canvas(width: int, height: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((height, width, 3)) * 60 + 150).astype(np.uint8)


def checker(size: int = 18, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    block = rng.integers(0, 2, size=(size // 3, size // 3))
    tile = np.kron(block, np.ones((3, 3)))[:size, :size]
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    for channel in range(3):
        rgb[..., channel] = (tile * 220 + 20).astype(np.uint8)
    return rgb


def click_pair(position: Tuple[int, int] = (60, 24)) -> tuple:
    canvas = noise_canvas(140, 60)
    target = checker(18)
    x, y = position
    canvas[y : y + target.shape[0], x : x + target.shape[1]] = target
    return canvas, target


def slider_pair(hole_x: int = 72) -> tuple:
    background = noise_canvas(160, 60, seed=5)
    slider = background.copy()
    slider[12:44, hole_x : hole_x + 14] = 238  # 缺口：一块纯色
    return slider, background


def block_puzzle_pair(
    hole_x: int = 176,
    hole_y: int = 40,
    width: int = 310,
    height: int = 155,
    seed: int = 7,
) -> tuple:
    """合成拼图滑块（blockPuzzle）：暗缺口 + 纯白内边界 + RGBA 拼图块。

    底图缺口填 20（"比较黑"），缺口的内边界描 255 高亮线；拼图块是竖条
    Hx47 RGBA，透明处为背景、不透明处为块本体，块的纵向位置与缺口一致。
    """
    rng = np.random.default_rng(seed)
    background = (rng.random((height, width, 3)) * 60 + 110).astype(np.uint8)
    piece_width = 47
    mask = np.zeros((height, piece_width), dtype=bool)
    body_top = hole_y + 11
    mask[body_top : hole_y + 46, :36] = True
    mask[hole_y : hole_y + 11, 10:26] = True  # 顶部凸起
    mask[body_top + 10 : body_top + 25, 36:45] = True  # 右侧凸起

    hole = background.copy()
    ys, xs = np.where(mask)
    hole[ys, hole_x + xs] = 20
    inner = mask.copy()
    inner[1:, :] &= mask[:-1, :]
    inner[:-1, :] &= mask[1:, :]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    border = mask & ~inner
    bys, bxs = np.where(border)
    hole[bys, hole_x + bxs] = 255

    piece = np.zeros((height, piece_width, 4), dtype=np.uint8)
    piece[..., :3] = 180
    piece[..., 3] = np.where(mask, 255, 0)
    return hole, piece


def wait_text_image(
    words=("渐", "令", "反"),
    centers=((84, 112), (112, 48), (224, 96)),
    angles=(-18, 18, 0),
    size: int = 36,
    width: int = 310,
    height: int = 155,
) -> tuple:
    """合成点选文字验证码（clickWord）：低饱和渐变底图 + 高饱和彩色字 + 旋转。

    需要系统中文字体（与 solvers/clickword/glyph.py 的候选一致）；找不到时抛 RuntimeError，
    由测试跳过错。
    """
    from PIL import Image, ImageDraw, ImageFont

    from solvers.clickword.glyph import _default_fonts

    fonts = _default_fonts()
    if not fonts:
        raise RuntimeError("no CJK font")
    font_path, font_index = fonts[0]
    xs = np.linspace(0, 1, width)[None, :]
    ys = np.linspace(0, 1, height)[:, None]
    base = np.stack(
        [
            150 + 30 * xs + 18 * ys,
            165 + 30 * xs + 18 * ys,
            200 + 20 * xs + 18 * ys,
        ],
        axis=-1,
    )
    rgb = np.clip(base, 0, 255).astype(np.uint8)
    colors = [(220, 40, 40), (40, 60, 220), (30, 150, 60), (200, 30, 160), (30, 140, 150), (210, 120, 20)]
    for index, (word, (cx, cy), angle) in enumerate(zip(words, centers, angles)):
        font = ImageFont.truetype(font_path, size, index=font_index)
        tile = Image.new("L", (size * 2, size * 2), 0)
        ImageDraw.Draw(tile).text((size // 2, size // 4), word, font=font, fill=255)
        ink = np.asarray(tile)
        ys_i, xs_i = np.where(ink > 100)
        crop = Image.fromarray(ink[ys_i.min() : ys_i.max() + 1, xs_i.min() : xs_i.max() + 1])
        if angle:
            crop = crop.rotate(angle, resample=Image.BILINEAR, expand=True)
        mask = np.asarray(crop) > 80
        gh, gw = mask.shape
        y0, x0 = cy - gh // 2, cx - gw // 2
        region = rgb[y0 : y0 + gh, x0 : x0 + gw]
        region[mask] = colors[index % len(colors)]
        rgb[y0 : y0 + gh, x0 : x0 + gw] = region
    return rgb, [list(c) for c in centers]
