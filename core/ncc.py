"""归一化互相关（NCC）滑窗：给"底图里找小图"这类点选验证码用。

实现要点
    - 互相关用 FFT 算（O(N log N)），不materialize 滑动窗口张量，
      大图也不会爆内存；
    - 局部均值/方差用积分图；
    - 峰值用"取最大 + 邻域抑制"逐个挑，天然支持多点选。
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from core.imaging import integral_image


def _window_sum(arr: np.ndarray, height: int, width: int) -> np.ndarray:
    integral = integral_image(arr)
    return (
        integral[height:, width:]
        - integral[:-height, width:]
        - integral[height:, :-width]
        + integral[:-height, :-width]
    )


def correlate2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """valid 区域的互相关：out[i, j] = sum image[i+k, j+l] * kernel[k, l]。"""
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    h, w = kernel.shape
    big_h, big_w = image.shape
    if h > big_h or w > big_w:
        raise ValueError("模板大于图像")
    size = (big_h + h - 1, big_w + w - 1)
    spectrum = np.fft.rfft2(image, size) * np.conj(np.fft.rfft2(kernel, size))
    full = np.fft.irfft2(spectrum, size)
    return full[: big_h - h + 1, : big_w - w + 1]


def ncc_map(image: np.ndarray, template: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """返回 [-1, 1] 的相似度图，形状 (H-h+1, W-w+1)。"""
    image = np.asarray(image, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    h, w = template.shape
    if h < 1 or w < 1 or image.ndim != 2:
        raise ValueError("NCC 需要二维图像与模板")
    centered = template - template.mean()
    norm = float(np.sqrt((centered * centered).sum()))
    if norm < eps:
        return np.zeros((max(0, image.shape[0] - h + 1), max(0, image.shape[1] - w + 1)))
    sums = _window_sum(image, h, w)
    squares = _window_sum(image * image, h, w)
    count = float(h * w)
    variance = np.maximum(squares - sums * sums / count, 0.0)
    numerator = correlate2d(image, centered)
    return numerator / (np.sqrt(variance) * norm + eps)


def find_peaks(score: np.ndarray, count: int = 1, min_distance: int = 6) -> List[Tuple[int, int, float]]:
    """取前 count 个峰值，返回 [(x, y, score)]；score <= 0 的不返回。"""
    if score.size == 0 or count <= 0:
        return []
    working = score.astype(np.float64).copy()
    h, w = working.shape
    peaks: List[Tuple[int, int, float]] = []
    for _ in range(count):
        flat = int(np.argmax(working))
        y, x = divmod(flat, w)
        value = float(working[y, x])
        if value <= 0:
            break
        peaks.append((int(x), int(y), value))
        y0, y1 = max(0, y - min_distance), min(h, y + min_distance + 1)
        x0, x1 = max(0, x - min_distance), min(w, x + min_distance + 1)
        working[y0:y1, x0:x1] = -1.0
    return peaks
