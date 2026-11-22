"""训练编排：读数据集 → 调方案 train() → 落盘模型 → 激活。

训练与识别共用同一份变体定义：方案在哪个变体下推理，就在哪个变体下训练，
两边不一致会立刻表现为"识别率莫名很低"（这是最容易踩的坑，写进文档）。
"""

from __future__ import annotations

from datetime import datetime

from core.errors import ConflictError, NotFoundError
from core.log import get_logger
from core.registry import Registry
from solvers.base import SolverContext

logger = get_logger("service.training")


def train_solver(
    registry: Registry,
    models,
    datasets,
    settings,
    type_id: str,
    key: str,
    variant: str,
    set_name: str,
    activate: bool = True,
) -> dict:
    specs = registry.specs(type_id, [key], [variant])
    if not specs:
        raise NotFoundError(f"没有这个方案组合：{type_id}.{key}@{variant}")
    spec = specs[0]
    solver = spec.cls(SolverContext(settings=settings, models=models), variant, spec.prior)
    if not solver.trainable:
        raise ConflictError(f"{type_id}.{key} 不支持训练（规则型方案）", code="not_trainable")

    samples = datasets.load_samples(set_name, type_id)
    if not samples:
        raise ConflictError(f"数据集 {set_name} 里没有类型 {type_id} 的样本", code="empty_dataset")
    logger.info("开始训练 %s：样本 %d 条", spec.full_id, len(samples))

    result = solver.train(samples)
    meta = {
        **result.meta,
        "type": type_id,
        "solver": key,
        "variant": variant,
        "dataset": set_name,
        "samples": len(samples),
        "metrics": result.metrics,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    version = models.save(type_id, key, variant, result.artifacts, meta)
    if activate:
        models.activate(type_id, key, variant, version)
    logger.info("训练完成 %s：version=%s metrics=%s", spec.full_id, version, result.metrics)
    return {"version": version, "activated": activate, "metrics": result.metrics, "meta": meta}


def train_all_variants(
    registry: Registry,
    models,
    datasets,
    settings,
    type_id: str,
    key: str,
    set_name: str,
    activate: bool = True,
) -> list:
    """一次把该方案声明的全部变体都训练一遍（每个变体一份子模）。"""
    results = []
    for spec in registry.specs(type_id, [key]):
        try:
            results.append(
                {
                    "variant": spec.variant,
                    **train_solver(
                        registry, models, datasets, settings, type_id, key, spec.variant, set_name, activate
                    ),
                }
            )
        except Exception as exc:  # 单个变体失败不阻断其它变体
            logger.error("变体 %s 训练失败：%s", spec.variant, exc)
            results.append({"variant": spec.variant, "error": f"{type(exc).__name__}: {exc}"})
    return results
