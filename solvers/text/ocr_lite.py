"""字符型验证码：与算术同一套切分/模板内核，输出识别文本。

真实场景里字符型验证码的干扰比算术更重（扭曲线、粘连、随机大小写），
所以默认给两组变体：一组压噪点、一组接断笔；样本够时各自训练。
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from core.chartrain import read_mask
from core.imaging import build_mask
from core.models import Candidate
from core.models import CaptchaType, ImageInputSpec
from core.registry import register_solver, register_type

register_type(
    CaptchaType(
        id="text",
        name="字符型验证码",
        description="固定字体的字母数字验证码，需要返回识别出的字符串（保留大小写）。",
        inputs=(ImageInputSpec("image", True, "含字符的验证码图（RGB）"),),
        output='{"text": "a3f9"}',
        how="灰度/去噪/二值化 → 垂直投影切字 → 模板逐字匹配；大小写不同的样本要分别标注。",
    )
)
from core.templates import TemplatePack
from solvers.base import Solver, SolveRequest, TrainResult


@register_solver
class TextTemplateSolver(Solver):
    type_id = "text"
    key = "template"
    label = "字符切分 + 模板匹配"
    description = (
        "灰度/去噪/二值化后按垂直投影切字，逐字模板匹配拼成字符串；"
        "适合固定字体、固定长度的字符型验证码，样本 200 张左右即可见效。"
    )
    VARIANTS = (
        "median3+otsu",
        "median3+otsu+close",
        "mean3+adaptive",
        "gauss3+scale2+otsu",
        "otsu",
    )
    PRIORS = {
        "median3+otsu": 0.60,
        "median3+otsu+close": 0.56,
        "mean3+adaptive": 0.54,
        "gauss3+scale2+otsu": 0.50,
        "otsu": 0.45,
    }
    requires = ("image",)
    trainable = True
    output_hint = '{"text": "a3f9"}'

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
        score = float(np.mean(read.char_scores)) if read.char_scores else 0.0
        if len(read.boxes) < 2:
            score *= 0.6
        elapsed = (time.perf_counter() - started) * 1000.0
        return [
            Candidate(
                payload={"text": read.text},
                score=min(1.0, max(0.0, score)),
                solver_id=self.id,
                variant=self.variant,
                prior=self.weight,
                detail={
                    "chars": read.details,
                    "boxes": [box.to_list() for box in read.boxes],
                    "length": len(read.boxes),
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
