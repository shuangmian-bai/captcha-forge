"""图像基础算子：灰度、二值化（含极性判断）、滤波、形态学、变体流水线。

所有算法只用 numpy + Pillow，不引 OpenCV——验证码图很小，这套足够，
也让"换台机器照 README 就能跑"成立（全局规则 2.1）。

关键约定
    掩膜 mask 一律是 bool 数组，True 表示"墨迹/字符"。
    变体（variant）是字符串，如 "median3+otsu+close"，按 '+' 顺序执行：
    先滤波（median3/mean3/gauss3/sharpen/scale2），再二值化（otsu/adaptive），
    最后形态学（dilate/erode/open/close）。没有二值化标记时默认补 otsu。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter

from core.errors import InvalidRequestError

BLUR_STEPS = {"gray", "median3", "mean3", "gauss3", "sharpen", "edges", "scale2"}
BINARIZE_STEPS = {"otsu", "adaptive"}
MORPH_STEPS = {"dilate", "erode", "open", "close"}
ALL_STEPS = BLUR_STEPS | BINARIZE_STEPS | MORPH_STEPS


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """RGB(A) → uint8 灰度；已是灰度则原样返回。"""
    if rgb.ndim == 2:
        return rgb.astype(np.uint8)
    arr = rgb[..., :3].astype(np.float32)
    # ITU-R BT.601 亮度权重：与常见验证码工具链一致，换算法会让模板特征漂移
    gray = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return np.clip(gray, 0, 255).astype(np.uint8)


def has_alpha(rgb: np.ndarray) -> bool:
    """图像是否带 alpha 通道（HxWx4）。"""
    return rgb.ndim == 3 and rgb.shape[2] == 4


def alpha_mask(rgb: np.ndarray, threshold: int = 60) -> np.ndarray | None:
    """从 RGBA 图提取不透明掩膜（True=拼图块本体）；无 alpha 通道返回 None。

    滑块拼图类验证码的"块"是 RGBA PNG，透明区域才是背景；没有 alpha 就无从
    知道块的轮廓，因此这里明确返回 None，由调用方决定跳过并记诊断。
    """
    if not has_alpha(rgb):
        return None
    return rgb[..., 3] > threshold


def _erode_cross(mask: np.ndarray) -> np.ndarray:
    """4 邻域腐蚀一次（只认上下左右，不认对角）：轮廓宽度稳定为 1 像素。"""
    out = mask.copy()
    out[1:, :] &= mask[:-1, :]
    out[:-1, :] &= mask[1:, :]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    return out


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    """掩膜内边界（True=边界像素）：mask 减去腐蚀一次。

    拼图块对齐用：把块的内边界与底图上的高亮缺口线/暗区对比，而不是拿整块
    面积做相关——缺口内部颜色可能和拼块本身接近，边界才携带轮廓信息。
    """
    if mask.ndim != 2 or not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return mask & ~_erode_cross(mask)


def _bright_background(gray: np.ndarray) -> bool:
    """判断背景是不是亮的：比较外圈（背景）与中心（可能是字）的均值。"""
    h, w = gray.shape
    if h < 6 or w < 6:
        return float(gray.mean()) > 127.0
    ring = max(1, min(h, w) // 8)
    border = np.concatenate(
        [
            gray[:ring, :].ravel(),
            gray[-ring:, :].ravel(),
            gray[:, :ring].ravel(),
            gray[:, -ring:].ravel(),
        ]
    )
    center = gray[ring:-ring, ring:-ring]
    center_mean = float(center.mean()) if center.size else float(gray.mean())
    return float(border.mean()) >= center_mean


def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu 全局阈值；空图返回 127。"""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    if total <= 0:
        return 127
    levels = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_total = float((levels * hist).sum())
    sum_bg = np.cumsum(levels * hist)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    between = np.nan_to_num(between, nan=0.0, posinf=0.0, neginf=0.0)
    return int(np.argmax(between))


def otsu_mask(gray: np.ndarray) -> np.ndarray:
    """Otsu 二值化，自动判定极性（暗字亮底 / 亮字暗底）。"""
    thr = otsu_threshold(gray)
    # 亮底时墨迹落在 [0, thr]，暗底时落在 (thr, 255]：Otsu 的 t 是"上界"语义，
    # 暗底若写成 >= 会把背景自己算成墨迹（实测会在纯色背景上产生满屏掩膜）。
    if _bright_background(gray):
        return gray <= thr
    return gray > thr


def _integral(arr: np.ndarray) -> np.ndarray:
    out = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    out[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
    return out


def adaptive_mask(gray: np.ndarray, window: int = 15, offset: float = 10.0) -> np.ndarray:
    """局部均值自适应二值化：应对渐变背景、光照不均。"""
    g = gray.astype(np.float64)
    h, w = g.shape
    radius = max(1, window // 2)
    integral = _integral(g)
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - radius, 0, h)
    y1 = np.clip(ys + radius + 1, 0, h)
    x0 = np.clip(xs - radius, 0, w)
    x1 = np.clip(xs + radius + 1, 0, w)
    total = (
        integral[y1[:, None], x1[None, :]]
        - integral[y0[:, None], x1[None, :]]
        - integral[y1[:, None], x0[None, :]]
        + integral[y0[:, None], x0[None, :]]
    )
    counts = np.maximum((y1 - y0)[:, None] * (x1 - x0)[None, :], 1)
    local_mean = total / counts
    if _bright_background(gray):
        return g < (local_mean - offset)
    return g > (local_mean + offset)


def _pil_op(gray: np.ndarray, op: Callable[[Image.Image], Image.Image]) -> np.ndarray:
    return np.asarray(op(Image.fromarray(gray.astype(np.uint8))), dtype=np.uint8)


def median3(gray: np.ndarray) -> np.ndarray:
    """3x3 中值：压椒盐噪点，代价是细笔画会掉一点。"""
    return _pil_op(gray, lambda img: img.filter(ImageFilter.MedianFilter(3)))


def mean3(gray: np.ndarray) -> np.ndarray:
    return _pil_op(gray, lambda img: img.filter(ImageFilter.BoxBlur(1)))


def gauss3(gray: np.ndarray) -> np.ndarray:
    return _pil_op(gray, lambda img: img.filter(ImageFilter.GaussianBlur(1.0)))


def sharpen(gray: np.ndarray) -> np.ndarray:
    """锐化：对"字被高斯噪点糊住"的图，先把边缘找回来。"""
    return _pil_op(gray, lambda img: img.filter(ImageFilter.UnsharpMask(radius=1, percent=180, threshold=2)))


def edges(gray: np.ndarray) -> np.ndarray:
    """边缘图：对"底色和图案颜色接近"的点选/滑块图，直接比灰度更稳。"""
    return _pil_op(gray, lambda img: img.filter(ImageFilter.FIND_EDGES))


def scale2(gray: np.ndarray) -> np.ndarray:
    """两倍放大：细笔画验证码切分后再识别更稳。"""
    h, w = gray.shape
    img = Image.fromarray(gray.astype(np.uint8)).resize((w * 2, h * 2), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _morph(mask: np.ndarray, size: int, take_max: bool) -> np.ndarray:
    size = max(3, size | 1)
    img = Image.fromarray((mask.astype(np.uint8) * 255))
    filtered = img.filter(ImageFilter.MaxFilter(size) if take_max else ImageFilter.MinFilter(size))
    return np.asarray(filtered, dtype=np.uint8) > 127


def dilate(mask: np.ndarray, size: int = 3) -> np.ndarray:
    return _morph(mask, size, True)


def erode(mask: np.ndarray, size: int = 3) -> np.ndarray:
    return _morph(mask, size, False)


def close(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """闭运算：接上被噪点切断的笔画。"""
    return erode(dilate(mask, size), size)


def open_(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """开运算：去掉孤立噪点。"""
    return dilate(erode(mask, size), size)


_FILTERS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "gray": lambda gray: gray,
    "median3": median3,
    "mean3": mean3,
    "gauss3": gauss3,
    "sharpen": sharpen,
    "edges": edges,
    "scale2": scale2,
}
_BINARIZERS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "otsu": otsu_mask,
    "adaptive": adaptive_mask,
}
_MORPH: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "dilate": dilate,
    "erode": erode,
    "open": open_,
    "close": close,
}


def parse_variant(variant: str) -> List[str]:
    """把 "median3+otsu+close" 解析成步骤列表，并对未知步骤直接报错。

    未知步骤静默忽略是"改配置没生效"的经典来源，所以这里宁可 400。
    """
    tokens = [token.strip().lower() for token in (variant or "").split("+") if token.strip()]
    unknown = [token for token in tokens if token not in ALL_STEPS]
    if unknown:
        raise InvalidRequestError(f"未知预处理步骤：{', '.join(unknown)}", code="bad_variant")
    if not any(token in BINARIZE_STEPS for token in tokens):
        tokens.append("otsu")
    return tokens


def build_mask(rgb: np.ndarray, variant: str) -> np.ndarray:
    """按变体流水线把彩色图变成墨迹掩膜。"""
    tokens = parse_variant(variant)
    gray = to_gray(rgb)
    mask = None
    for token in tokens:
        if token in _FILTERS:
            if mask is not None:
                raise InvalidRequestError("二值化之后不允许再滤波：" + variant, code="bad_variant")
            gray = _FILTERS[token](gray)
        elif token in _BINARIZERS:
            mask = _BINARIZERS[token](gray)
        else:
            if mask is None:
                raise InvalidRequestError("形态学步骤必须出现在二值化之后：" + variant, code="bad_variant")
            mask = _MORPH[token](mask)
    if mask is None:
        mask = otsu_mask(gray)
    return mask


def build_gray(rgb: np.ndarray, variant: str) -> np.ndarray:
    """只做灰度 + 滤波（不二值化），给 NCC / 差分这类需要连续灰度的方案用。"""
    tokens = [token.strip().lower() for token in (variant or "").split("+") if token.strip()]
    unknown = [token for token in tokens if token not in BLUR_STEPS]
    if unknown:
        raise InvalidRequestError(f"灰度流水线不支持步骤：{', '.join(unknown)}", code="bad_variant")
    gray = to_gray(rgb)
    for token in tokens:
        gray = _FILTERS[token](gray)
    return gray


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """掩膜缩放（特征提取用），返回 float32 0/1 数组。"""
    img = Image.fromarray((mask.astype(np.uint8) * 255)).resize((width, height), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def integral_image(arr: np.ndarray) -> np.ndarray:
    """供 service/solvers 复用的积分图（局部和、NCC 都用它）。"""
    return _integral(arr)

def saturation_mask(rgb: np.ndarray, threshold: int = 90) -> np.ndarray:
    """高饱和色块掩膜（True=饱和度高）。

    点选文字类验证码（如 AJ-Captcha clickWord）常用彩色字叠在低饱和渐变/照片底图上：
    逐像素 max(RGB)-min(RGB) 大于阈值即可把彩色字分离出来。
    """
    if rgb.ndim != 3:
        return np.zeros(rgb.shape[:2], dtype=bool)
    arr = rgb[..., :3].astype(np.int16)
    sat = arr.max(axis=2) - arr.min(axis=2)
    return sat > int(threshold)


def connected_boxes(mask: np.ndarray, dilate_size: int = 5) -> List[Tuple[int, int, int, int]]:
    """连通域外接框（可选先膨胀把断裂笔画连起来），返回 [(x0, y0, x1, y1), ...]（含端点）。

    纯 Python BFS 实现（验证码图很小），不引 scipy / OpenCV。
    """
    if mask.ndim != 2 or not mask.any():
        return []
    grown = mask.astype(bool)
    if dilate_size and dilate_size > 1:
        img = Image.fromarray((grown.astype(np.uint8) * 255))
        grown = np.asarray(img.filter(ImageFilter.MaxFilter(max(3, int(dilate_size) | 1)))) > 127
    height, width = grown.shape
    seen = np.zeros_like(grown, dtype=bool)
    boxes: List[Tuple[int, int, int, int]] = []
    for y in range(height):
        for x in range(width):
            if not grown[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            x0 = x1 = x
            y0 = y1 = y
            while stack:
                cy, cx = stack.pop()
                if cx < x0:
                    x0 = cx
                elif cx > x1:
                    x1 = cx
                if cy < y0:
                    y0 = cy
                elif cy > y1:
                    y1 = cy
                for ny in range(max(0, cy - 1), min(height, cy + 2)):
                    for nx in range(max(0, cx - 1), min(width, cx + 2)):
                        if grown[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            boxes.append((x0, y0, x1, y1))
    boxes.sort(key=lambda box: (box[1], box[0]))
    return boxes
