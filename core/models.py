"""跨模块共用的数据模型（契约唯一真源）。

这些结构同时被 solvers（产出）、service（聚合）、api（序列化）使用，
因此放在 core 且只依赖标准库，避免任何一层反向依赖。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class ImageInputSpec:
    """一个验证码类型需要哪些输入图。"""

    name: str
    required: bool
    description: str


@dataclass(frozen=True)
class CaptchaType:
    """验证码类型（算术、点选、滑块……）。

    类型只描述"输入是什么、输出是什么、处理思路"，不含任何算法实现；
    具体怎么解由挂在它下面的处理方案（SolverSpec）决定。
    """

    id: str
    name: str
    description: str
    inputs: Tuple[ImageInputSpec, ...]
    output: str
    how: str = ""


@dataclass
class Candidate:
    """一条处理结果。同一请求会拿到多条，按分数排序后交给使用者挑选。"""

    payload: Dict[str, Any]
    score: float
    solver_id: str
    variant: str
    prior: float = 0.5
    detail: Dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def key(self) -> str:
        """同答案判定用的稳定键：payload 的规范化 JSON 摘要。"""
        canonical = json.dumps(self.payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]

    def weight(self) -> float:
        """参与投票的权重：先验（方案可信度）× 自身置信度。"""
        return max(0.0, min(1.0, self.prior)) * max(0.0, min(1.0, self.score))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "payload": self.payload,
            "score": round(float(self.score), 4),
            "solver": self.solver_id,
            "variant": self.variant,
            "prior": round(float(self.prior), 4),
            "elapsed_ms": round(float(self.elapsed_ms), 2),
            "detail": self.detail,
        }


@dataclass
class MergedCandidate:
    """同答案合并后的候选，供 api 输出。"""

    payload: Dict[str, Any]
    score: float
    votes: int
    members: list = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "payload": self.payload,
            "score": round(float(self.score), 4),
            "votes": self.votes,
            "methods": [m.to_dict() for m in self.members],
        }


@dataclass
class ImageMeta:
    width: int
    height: int
    mode: str
