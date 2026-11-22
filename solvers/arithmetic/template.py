"""算术验证码：字符切分 + 模板匹配 + 表达式求值。

为什么这样解
    算术验证码的信息量全在"渲染出来的那几个字符"上：识别出 "7+8" 之后
    余下的只是求值，不需要理解语义。用模板匹配保证零重依赖（不装 torch 也能跑），
    用模板库保证可训练（每个预处理变体一份子模）。

输出契约
    payload = {"answer": <int|float>}，正文识别结果放 detail.text，
    这样不同变体的方案只要答案一致就能在排序层合并投票。
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from core import expr
from core.chartrain import read_mask
from core.imaging import build_mask
from core.models import Candidate
from core.models import CaptchaType, ImageInputSpec
from core.registry import register_solver, register_type

register_type(
    CaptchaType(
        id="arithmetic",
        name="算术验证码",
        description="图里是一道四则运算题（如 7+8=?），需要返回计算结果。",
        inputs=(ImageInputSpec("image", True, "含算式的验证码图（RGB）"),),
        output='{"answer": 15}',
        how="字符切分 → 模板逐字识别 → 安全求值；不同噪点/干扰线用不同预处理变体，各自一份子模。",
    )
)
from core.templates import TemplatePack
from solvers.base import Solver, SolveRequest, TrainResult


@register_solver
class ArithmeticTemplateSolver(Solver):
    type_id = "arithmetic"
    key = "template"
    label = "字符切分 + 模板匹配 + 表达式求值"
    description = (
        "对图片做灰度/去噪/二值化后按垂直投影切字，用训练好的字符模板逐字识别，"
        "拼成表达式后安全求值。每个预处理变体单独训练子模，适配不同噪点与干扰线。"
    )
    VARIANTS = (
        "median3+otsu",
        "median3+otsu+close",
        "mean3+adaptive",
        "gauss3+scale2+otsu",
        "otsu",
        "median3+otsu+dilate",
    )
    PRIORS = {
        "median3+otsu": 0.72,
        "median3+otsu+close": 0.66,
        "mean3+adaptive": 0.62,
        "gauss3+scale2+otsu": 0.58,
        "otsu": 0.50,
        "median3+otsu+dilate": 0.44,
    }
    requires = ("image",)
    trainable = True
    output_hint = '{"answer": 15}'

    def _pack(self) -> Optional[TemplatePack]:
        return self.ctx.models.load(self.type_id, self.key, self.variant)

    def available(self):
        if self._pack() is None:
            return False, f"变体 {self.variant} 还没有子模，先训练：scripts/train.py"
        return True, ""

    def solve(self, request: SolveRequest) -> List[Candidate]:
        pack = self._pack()
        if pack is None:
            return []
        started = time.perf_counter()
        mask = build_mask(request.images["image"], self.variant)
        read = read_mask(pack, mask)
        if not read.text:
            return []
        try:
            answer = expr.evaluate(read.text)
        except expr.ExprError as exc:
            self.log.info("识别文本无法求值：%r（%s）", read.text, exc)
            return []
        score = float(np.mean(read.char_scores)) if read.char_scores else 0.0
        # 切出的字太少说明分割失败，即便模板相似度高也不能信
        if len(read.boxes) < 3:
            score *= 0.5
        elapsed = (time.perf_counter() - started) * 1000.0
        return [
            Candidate(
                payload={"answer": answer},
                score=min(1.0, max(0.0, score)),
                solver_id=self.id,
                variant=self.variant,
                prior=self.weight,
                detail={
                    "text": read.text,
                    "normalized": expr.normalize(read.text),
                    "chars": read.details,
                    "boxes": [box.to_list() for box in read.boxes],
                },
                elapsed_ms=elapsed,
            )
        ]

    def train(self, samples) -> TrainResult:
        from core.chartrain import train_char_pack

        pack, metrics = train_char_pack(samples, self.variant)
        return TrainResult(
            artifacts={"model.npz": pack.to_bytes()},
            meta={"kind": "char-template", "variant": self.variant, "classes": pack.classes},
            metrics=metrics,
        )
