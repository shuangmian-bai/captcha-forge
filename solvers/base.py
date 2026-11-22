"""Solver 契约：所有处理方案必须实现的最小接口。

约定
    - 一个 Solver 子类 = 一种算法家族（如"模板匹配"），VARIANTS 声明它支持哪些
      预处理画像；注册表按 (type, key, variant) 展开成可执行组合；
    - solve() 只返回候选，不做排序（排序在 service/scoring.py 统一做，
      否则每个方案各排一次，阈值与语义必然漂移）；
    - 缺输入、缺子模、跑不动时返回空列表或抛明确异常，由调度器记录诊断，
      不允许静默返回一个假答案。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.log import get_logger
from core.models import Candidate
from core.chartrain import TrainSample


@dataclass
class SolveOptions:
    top_k: int = 3
    min_score: float = 0.0
    timeout_ms: int = 8000
    expect: int = 1
    hints: Dict[str, Any] = field(default_factory=dict)
    solvers: Optional[List[str]] = None
    variants: Optional[List[str]] = None


@dataclass
class SolveRequest:
    """一次识别的归一化输入：type + 已解码的图像 + 选项。"""

    type_id: str
    images: Dict[str, np.ndarray]
    options: SolveOptions = field(default_factory=SolveOptions)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainResult:
    """训练产物：文件名 → 字节内容，由 service 统一落盘与激活。"""

    artifacts: Dict[str, bytes]
    meta: Dict[str, Any]
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SolverContext:
    """运行期依赖：配置、模型库、日志。用鸭子类型避免与 service 循环依赖。"""

    settings: Any
    models: Any

    @property
    def logger(self):
        return get_logger("solver")


class Solver:
    type_id: ClassVar[str] = ""
    key: ClassVar[str] = ""
    label: ClassVar[str] = ""
    description: ClassVar[str] = ""
    VARIANTS: ClassVar[Tuple[str, ...]] = ("otsu",)
    PRIORS: ClassVar[Dict[str, float]] = {}
    prior: ClassVar[float] = 0.5
    requires: ClassVar[Tuple[str, ...]] = ("image",)
    trainable: ClassVar[bool] = False
    output_hint: ClassVar[str] = ""

    def __init__(self, ctx: SolverContext, variant: Optional[str] = None, prior: Optional[float] = None) -> None:
        self.ctx = ctx
        self.variant = variant or self.VARIANTS[0]
        self.weight = float(prior if prior is not None else self.PRIORS.get(self.variant, self.prior))
        self.log = get_logger(f"solver.{self.type_id}.{self.key}")

    @property
    def id(self) -> str:
        return f"{self.type_id}.{self.key}"

    def missing_inputs(self, images: Dict[str, np.ndarray]) -> List[str]:
        return [name for name in self.requires if name not in images]

    def available(self) -> Tuple[bool, str]:
        return True, ""

    def solve(self, request: SolveRequest) -> List[Candidate]:
        raise NotImplementedError

    def train(self, samples: Sequence[TrainSample]) -> TrainResult:
        raise NotImplementedError(f"{self.id} 不支持训练")

    def describe(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type_id,
            "key": self.key,
            "variant": self.variant,
            "label": self.label,
            "description": self.description,
            "requires": list(self.requires),
            "trainable": self.trainable,
            "prior": round(self.weight, 4),
            "output": self.output_hint,
        }


class NotTrainableError(RuntimeError):
    """方案没有训练环节时的明确语义（调度层据此返回 409 而不是 500）。"""
