"""点选验证码：在多尺度归一化互相关图里找目标图标坐标。

输入约定
    image  = 底图（被点选的整张图）
    target = 目标小图（提示里给的那张图标）
输出约定
    payload = {"points": [[x, y], ...]}，坐标是目标中心点（像素，保留 1 位小数），
    detail 里给左上角坐标、模板尺寸与每个点的相似度，便于前端画框核对。

为什么给多个点：点选类验证码经常要求"依次点 3 个相同图标"，
这时按相似度取前 N 个峰（N 由 options.expect 控制）比只返回一个更实用；
N=1 时行为与单点匹配一致。
"""

from __future__ import annotations

import time
from typing import List

import numpy as np

from core.imaging import build_gray
from core.models import Candidate
from core.ncc import find_peaks, ncc_map
from core.models import CaptchaType, ImageInputSpec
from core.registry import register_solver, register_type

register_type(
    CaptchaType(
        id="click",
        name="点选坐标",
        description="在底图上找出目标图标的中心坐标，可一次返回多个点（按相似度排序）。",
        inputs=(
            ImageInputSpec("image", True, "被点选的底图（RGB）"),
            ImageInputSpec("target", True, "目标小图/提示图标（RGB）"),
        ),
        output='{"points": [[120.5, 88.0]]}',
        how="目标小图在底图上做多尺度 NCC，取若干互不重叠的峰作为点击点；坐标为目标中心。",
    )
)
from solvers.base import Solver, SolveRequest


@register_solver
class ClickNccSolver(Solver):
    type_id = "click"
    key = "ncc"
    label = "归一化互相关模板匹配"
    description = (
        "把目标小图在底图上滑窗做 NCC（FFT 实现，大图不爆内存），"
        "取相似度最高的若干峰作为点击点；对缩放敏感，模板尺寸应与底图一致。"
    )
    VARIANTS = ("gray", "gauss3", "edges")
    PRIORS = {"gray": 0.66, "gauss3": 0.60, "edges": 0.52}
    requires = ("image", "target")
    trainable = False
    output_hint = '{"points": [[120.5, 88.0]]}'

    def solve(self, request: SolveRequest) -> List[Candidate]:
        started = time.perf_counter()
        image = build_gray(request.images["image"], self.variant)
        target = build_gray(request.images["target"], self.variant)
        if target.shape[0] > image.shape[0] or target.shape[1] > image.shape[1]:
            self.log.info("目标图 %s 大于底图 %s，跳过", target.shape, image.shape)
            return []
        if float(target.std()) < 1e-3:
            self.log.info("目标图近乎纯色，NCC 无意义")
            return []
        expect = max(1, min(6, int(request.options.expect or 1)))
        score_map = ncc_map(image, target)
        peaks = find_peaks(score_map, count=expect, min_distance=max(4, min(target.shape) // 2))
        peaks = [peak for peak in peaks if peak[2] >= 0.2]
        if not peaks:
            return []
        height, width = target.shape
        points = [[round(x + width / 2.0, 1), round(y + height / 2.0, 1)] for x, y, _ in peaks]
        score = float(np.mean([peak[2] for peak in peaks]))
        elapsed = (time.perf_counter() - started) * 1000.0
        return [
            Candidate(
                payload={"points": points},
                score=min(1.0, max(0.0, score)),
                solver_id=self.id,
                variant=self.variant,
                prior=self.weight,
                detail={
                    "corners": [[x, y] for x, y, _ in peaks],
                    "scores": [round(value, 4) for _, _, value in peaks],
                    "target_size": [int(width), int(height)],
                    "image_size": [int(image.shape[1]), int(image.shape[0])],
                },
                elapsed_ms=elapsed,
            )
        ]
