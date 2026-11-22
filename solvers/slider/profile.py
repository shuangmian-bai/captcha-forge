"""滑块验证码：用"带缺口图 - 完整背景图"的列差分找缺口横坐标。

两种方案（同一文件里给出，注册表按 key 区分）
    profile：有完整背景图时最稳，缺口处像素差异最大；
    edge   ：只有一张图时退化为"找最强竖直边缘"，先验更低（容易误命中干扰线）。

输出契约
    payload = {"x": <int>}，单位是图像像素；detail 给峰值显著度与候选列。
"""

from __future__ import annotations

import time
from typing import List

import numpy as np

from core.imaging import build_gray
from core.models import Candidate
from core.models import CaptchaType, ImageInputSpec
from core.registry import register_solver, register_type

register_type(
    CaptchaType(
        id="slider",
        name="滑块验证码",
        description="返回缺口从左边界起的横坐标（像素），用于计算拖动距离。",
        inputs=(
            ImageInputSpec("image", True, "带缺口的滑块图（RGB）"),
            ImageInputSpec("background", False, "完整背景图（有它时用列差分，更稳）"),
        ),
        output='{"x": 78}',
        how="有背景图时逐像素求差取列峰值；只有一张图时退化为竖直边缘搜索（先验更低）。",
    )
)
from solvers.base import Solver, SolveRequest

_MIN_BUTTON_RATIO = 0.25  # 滑块按钮固定在左侧，这段区间不参与搜索（实测有效）


def _moving_average(values: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1 or values.size < window:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values, kernel, mode="same")


def _left_edge(profile: np.ndarray, index: int, ratio: float = 0.6) -> int:
    """从峰值列向左走到"明显低于峰值"的位置：滑块要的是缺口左沿，不是峰值中心。

    实测：缺口是十几像素宽的均匀色块，直接取 argmax 会得到缺口中心，
    拖动距离会整体偏右 6-8 像素，这一步把偏差压到 1-2 像素。
    """
    threshold = float(profile[index]) * ratio
    left = int(index)
    while left - 1 >= 0 and float(profile[left - 1]) >= threshold:
        left -= 1
    return left


def _prominence(profile: np.ndarray, index: int) -> float:
    baseline = float(np.median(profile))
    spread = float(np.std(profile)) + 1e-6
    return (float(profile[index]) - baseline) / spread


@register_solver
class SliderProfileSolver(Solver):
    type_id = "slider"
    key = "profile"
    label = "列差分峰值（需要完整背景图）"
    description = (
        "带缺口图与完整背景图逐像素求差，按列求和后取峰值列作为缺口位置；"
        "跳过左侧滑块按钮区域，避免把按钮本身当缺口。"
    )
    VARIANTS = ("gray", "gauss3")
    PRIORS = {"gray": 0.70, "gauss3": 0.64}
    requires = ("image", "background")
    trainable = False
    output_hint = '{"x": 78}'

    def solve(self, request: SolveRequest) -> List[Candidate]:
        started = time.perf_counter()
        image = build_gray(request.images["image"], self.variant)
        background = build_gray(request.images["background"], self.variant)
        if image.shape != background.shape:
            self.log.info("缺口图与背景图尺寸不一致：%s vs %s", image.shape, background.shape)
            return []
        diff = np.abs(image.astype(np.float64) - background.astype(np.float64))
        profile = _moving_average(diff.sum(axis=0), 5)
        start = int(image.shape[1] * _MIN_BUTTON_RATIO)
        if start >= profile.size:
            return []
        index = start + int(np.argmax(profile[start:]))
        value = _prominence(profile, index)
        index = _left_edge(profile, index)
        score = float(np.clip(0.45 + value / 8.0, 0.0, 0.96))
        elapsed = (time.perf_counter() - started) * 1000.0
        return [
            Candidate(
                payload={"x": int(index)},
                score=score,
                solver_id=self.id,
                variant=self.variant,
                prior=self.weight,
                detail={
                    "prominence": round(value, 3),
                    "profile_peak": round(float(profile[index]), 2),
                    "search_from": start,
                    "image_size": [int(image.shape[1]), int(image.shape[0])],
                },
                elapsed_ms=elapsed,
            )
        ]


@register_solver
class SliderEdgeSolver(Solver):
    type_id = "slider"
    key = "edge"
    label = "竖直边缘搜索（单图可用）"
    description = (
        "只有一张滑块图时，按列的梯度能量找最强竖直边缘作为缺口左沿；"
        "干扰线多的图容易误判，因此先验分数刻意压低。"
    )
    VARIANTS = ("gray", "gauss3")
    PRIORS = {"gray": 0.42, "gauss3": 0.38}
    requires = ("image",)
    trainable = False
    output_hint = '{"x": 78}'

    def solve(self, request: SolveRequest) -> List[Candidate]:
        started = time.perf_counter()
        gray = build_gray(request.images["image"], self.variant).astype(np.float64)
        gradient = np.abs(np.diff(gray, axis=1))
        profile = _moving_average(gradient.sum(axis=0), 5)
        start = int(gray.shape[1] * _MIN_BUTTON_RATIO)
        if start >= profile.size:
            return []
        index = start + int(np.argmax(profile[start:]))
        value = _prominence(profile, index)
        index = _left_edge(profile, index)
        score = float(np.clip(0.30 + value / 12.0, 0.0, 0.80))
        elapsed = (time.perf_counter() - started) * 1000.0
        return [
            Candidate(
                payload={"x": int(index)},
                score=score,
                solver_id=self.id,
                variant=self.variant,
                prior=self.weight,
                detail={
                    "prominence": round(value, 3),
                    "search_from": start,
                    "image_size": [int(gray.shape[1]), int(gray.shape[0])],
                },
                elapsed_ms=elapsed,
            )
        ]
