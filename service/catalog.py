"""目录聚合：类型 → 方案（含变体）→ 子模状态，供前端与调用方自检。"""

from __future__ import annotations

from typing import Dict, List

from core.models import CaptchaType
from core.registry import Registry
from solvers.base import SolverContext


def _type_payload(captcha_type: CaptchaType) -> Dict:
    return {
        "id": captcha_type.id,
        "name": captcha_type.name,
        "description": captcha_type.description,
        "how": captcha_type.how,
        "output": captcha_type.output,
        "inputs": [
            {"name": item.name, "required": item.required, "description": item.description}
            for item in captcha_type.inputs
        ],
    }


def build_catalog(registry: Registry, models, settings) -> Dict:
    context = SolverContext(settings=settings, models=models)
    types: List[Dict] = []
    for type_id, captcha_type in registry.types().items():
        solvers: List[Dict] = []
        for spec in registry.specs(type_id):
            try:
                solver = spec.cls(context, spec.variant, spec.prior)
                ok, reason = solver.available()
                payload = solver.describe()
            except Exception as exc:  # 单个方案写坏了不影响整份目录
                ok, reason = False, f"构造失败：{type(exc).__name__}: {exc}"
                payload = {"id": spec.id, "type": type_id, "key": spec.key, "variant": spec.variant}
            payload.update(
                {
                    "available": ok,
                    "reason": reason,
                    "model": models.load_meta(type_id, spec.key, spec.variant),
                }
            )
            solvers.append(payload)
        types.append({**_type_payload(captcha_type), "solvers": solvers})
    return {
        "types": types,
        "models": models.list_models(),
        "sources": registry.sources(),
    }
