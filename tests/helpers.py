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
