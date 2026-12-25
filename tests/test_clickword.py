"""点选文字（clickWord）字形匹配方案测试：合成彩色散字图 + 候选框定位。"""

from __future__ import annotations

import numpy as np
import pytest

from core.imaging import connected_boxes, saturation_mask
from solvers.base import SolveOptions, SolveRequest

from .helpers import wait_text_image


def _solve(dispatcher, type_id, images, **kwargs):
    options = SolveOptions(**kwargs)
    return dispatcher.solve(SolveRequest(type_id=type_id, images=images, options=options))


def _sample():
    try:
        return wait_text_image()
    except RuntimeError:
        pytest.skip("系统没有可用中文字体")


def test_catalog_registers_clickword_type(dispatcher):
    report = _solve(
        dispatcher,
        "clickword",
        {"image": np.zeros((40, 120, 3), dtype=np.uint8)},
        hints={},
    )
    assert report["results"] == []


def test_saturation_mask_and_connected_boxes():
    image, _ = _sample()
    mask = saturation_mask(image, 90)
    assert int(mask.sum()) > 300
    boxes = connected_boxes(mask, dilate_size=5)
    assert len(boxes) >= 3


def test_clickword_glyph_returns_points_in_word_order(dispatcher):
    image, expected = _sample()
    words = ["渐", "令", "反"]
    report = _solve(
        dispatcher,
        "clickword",
        {"image": image},
        solvers=["glyph"],
        variants=["auto"],
        hints={"wordList": words},
        timeout_ms=60000,
    )
    results = report["results"]
    assert results, report["diagnostics"]
    points = results[0]["payload"]["points"]
    assert len(points) == len(words)
    for (px, py), (ex, ey) in zip(points, expected):
        assert abs(px - ex) <= 12 and abs(py - ey) <= 12, (points, expected)


def test_clickword_missing_wordlist_returns_no_candidate(dispatcher):
    image, _ = _sample()
    report = _solve(dispatcher, "clickword", {"image": image}, solvers=["glyph"])
    assert report["results"] == []
    assert report["diagnostics"]["candidates"] == 0
