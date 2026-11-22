"""图像算子：极性判断、变体解析、灰度流水线。"""

import numpy as np
import pytest

from core import imaging
from core.errors import InvalidRequestError


def _block(bright_background: bool) -> np.ndarray:
    gray = np.full((40, 80), 240 if bright_background else 20, dtype=np.uint8)
    gray[10:30, 20:40] = 20 if bright_background else 240
    return np.stack([gray] * 3, axis=-1)


def test_otsu_mask_bright_background():
    mask = imaging.otsu_mask(imaging.to_gray(_block(True)))
    assert mask[15, 25]
    assert not mask[0, 0]


def test_otsu_mask_dark_background():
    mask = imaging.otsu_mask(imaging.to_gray(_block(False)))
    assert mask[15, 25]
    assert not mask[0, 0]


def test_adaptive_mask_finds_ink():
    mask = imaging.adaptive_mask(imaging.to_gray(_block(True)))
    assert mask[15, 25]
    assert mask[0, 0] is np.False_ or not mask[0, 0]


def test_build_mask_runs_pipeline():
    mask = imaging.build_mask(_block(True), "median3+otsu")
    assert mask.sum() > 100


def test_unknown_variant_rejected():
    with pytest.raises(InvalidRequestError):
        imaging.parse_variant("median3+magic")


def test_filter_after_binarize_rejected():
    with pytest.raises(InvalidRequestError):
        imaging.build_mask(_block(True), "otsu+median3")


def test_build_gray_rejects_binarize_tokens():
    with pytest.raises(InvalidRequestError):
        imaging.build_gray(_block(True), "otsu")


def test_scale2_doubles_size():
    gray = imaging.to_gray(_block(True))
    assert imaging.scale2(gray).shape == (gray.shape[0] * 2, gray.shape[1] * 2)
