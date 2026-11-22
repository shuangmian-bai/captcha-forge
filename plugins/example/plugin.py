"""外部插件样板：不修改主仓库任何代码，经 CAPTCHA_PLUGIN_DIRS 加载。

放法
    把本文件所在目录加进 config/.env 的 CAPTCHA_PLUGIN_DIRS（多个用逗号分隔），
    重启服务即生效。

接口
    模块级 SOLVERS = [Solver 子类, ...]，TYPES = [CaptchaType, ...]（类型元信息）。
    子类可以直接用主仓库的 core.* 工具（灰度、二值化、NCC 等），也可以自带实现。

本例
    demo.mirror 返回图片尺寸与墨迹占比，用来验证"新类型能在不碰主仓库的情况下
    出现在 /api/v1/catalog 并参与 /api/v1/solve 的排序"。
"""

from __future__ import annotations

import time
from typing import List

import numpy as np

from core.imaging import build_mask
from core.models import Candidate, CaptchaType, ImageInputSpec
from solvers.base import Solver, SolveRequest

TYPES = [
    CaptchaType(
        id="demo",
        name="演示类型（插件）",
        description="用于验证插件机制：不实现识别，只回报图像尺寸与墨迹占比。",
        inputs=(ImageInputSpec("image", True, "任意验证码图"),),
        output='{"width": 120, "height": 40, "ink_ratio": 0.18}',
        how="读取图像尺寸与二值化后的墨迹占比，验证插件能被发现并参与排序。",
    )
]


class DemoMirrorSolver(Solver):
    type_id = "demo"
    key = "mirror"
    label = "图像体检（插件示例）"
    description = "返回宽高与墨迹占比，用来确认插件加载链路可用。"
    VARIANTS = ("otsu",)
    PRIORS = {"otsu": 0.5}
    requires = ("image",)
    trainable = False
    output_hint = '{"width": 120, "height": 40, "ink_ratio": 0.18}'

    def solve(self, request: SolveRequest) -> List[Candidate]:
        started = time.perf_counter()
        image = request.images["image"]
        mask = build_mask(image, self.variant)
        height, width = mask.shape
        ink_ratio = float(mask.mean()) if mask.size else 0.0
        elapsed = (time.perf_counter() - started) * 1000.0
        return [
            Candidate(
                payload={
                    "width": int(width),
                    "height": int(height),
                    "ink_ratio": round(ink_ratio, 4),
                },
                score=1.0,
                solver_id=self.id,
                variant=self.variant,
                prior=self.weight,
                detail={"plugin": True},
                elapsed_ms=elapsed,
            )
        ]


SOLVERS = [DemoMirrorSolver]
