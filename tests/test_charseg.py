"""字符切分：短横杠保留、粘连切分、特征归一化。"""

import numpy as np

from core import charseg


def test_keeps_dash_between_digits():
    mask = np.zeros((44, 100), dtype=bool)
    mask[8:36, 4:18] = True
    mask[20:23, 24:36] = True
    mask[8:36, 42:56] = True
    boxes = charseg.segment(mask)
    assert len(boxes) == 3
    assert boxes[1].height <= 4


def test_drops_square_noise_blob():
    mask = np.zeros((44, 100), dtype=bool)
    mask[8:36, 4:18] = True
    mask[8:36, 42:56] = True
    mask[2:5, 80:83] = True  # 3x3 噪点
    boxes = charseg.segment(mask)
    assert len(boxes) == 2


def test_splits_wide_box_by_median_width():
    mask = np.zeros((44, 120), dtype=bool)
    mask[8:36, 4:18] = True
    mask[8:36, 30:74] = True  # 两个字粘成一块
    mask[8:36, 86:100] = True
    boxes = charseg.segment(mask)
    assert len(boxes) >= 4


def test_char_feature_is_normalized():
    mask = np.zeros((30, 40), dtype=bool)
    mask[5:25, 5:15] = True
    box = charseg.CharBox(5, 5, 15, 25)
    feat = charseg.char_feature(mask, box)
    assert feat.shape == (charseg.FEAT_DIM,)
    assert abs(float(np.linalg.norm(feat)) - 1.0) < 1e-5
