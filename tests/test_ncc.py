"""NCC：与暴力解一致、峰值定位正确。"""

import numpy as np

from core import ncc


def test_correlate_matches_bruteforce():
    rng = np.random.default_rng(0)
    image = rng.random((20, 30))
    kernel = rng.random((5, 6))
    fast = ncc.correlate2d(image, kernel)
    brute = np.zeros((16, 25))
    for i in range(16):
        for j in range(25):
            brute[i, j] = (image[i : i + 5, j : j + 6] * kernel).sum()
    assert np.abs(fast - brute).max() < 1e-9


def test_ncc_finds_embedded_patch():
    rng = np.random.default_rng(3)
    canvas = rng.random((60, 80)) * 0.2
    template = rng.random((12, 14))
    canvas[20:32, 30:44] = template
    score = ncc.ncc_map(canvas, template)
    peaks = ncc.find_peaks(score, count=1)
    assert peaks[0][0] == 30 and peaks[0][1] == 20
    assert peaks[0][2] > 0.99


def test_find_peaks_respects_min_distance():
    score = np.zeros((30, 30))
    score[5, 5] = 0.9
    score[6, 6] = 0.8
    peaks = ncc.find_peaks(score, count=2, min_distance=4)
    assert len(peaks) == 1
