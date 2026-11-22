"""插件注册表：把"类型"与"处理方案（含预处理变体）"收进一张表。

扩展方式（三选一，优先级从高到低）
    1) 代码内新增：在 solvers/<type>/ 下写 Solver 子类并加 @register_solver；
    2) 外部插件目录：CAPTCHA_PLUGIN_DIRS 指向的目录里放 plugin.py，
       模块级暴露 SOLVERS（Solver 子类列表）与 TYPES（CaptchaType 列表）；
    3) 独立包：setup.py/pyproject 里声明 entry_points 分组 captchaforge.solvers。

为什么用"重新发现 + reload"而不是常驻单例：
    插件是运行期可替换的资产（第三方方案、私有模型适配），reload 才能让
    "改了插件文件就生效"成立；代价只是几百毫秒的重新导入。
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import itertools
import pkgutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Type

from core.log import get_logger
from core.models import CaptchaType

logger = get_logger("core.registry")

_SKIP_MODULES = {"solvers", "solvers.base"}
_PLUGIN_COUNTER = itertools.count(1)


@dataclass(frozen=True)
class SolverSpec:
    """一个可执行的"类型 + 方案 + 变体"组合。"""

    type_id: str
    key: str
    variant: str
    prior: float
    cls: Type
    source: str

    @property
    def id(self) -> str:
        return f"{self.type_id}.{self.key}"

    @property
    def full_id(self) -> str:
        return f"{self.id}@{self.variant}"

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "type": self.type_id,
            "variant": self.variant,
            "prior": round(float(self.prior), 4),
            "source": self.source,
        }


class Registry:
    def __init__(self) -> None:
        self._specs: List[SolverSpec] = []
        self._types: Dict[str, CaptchaType] = {}
        self._seen: Dict[str, SolverSpec] = {}

    def add_type(self, captcha_type: CaptchaType) -> None:
        self._types[captcha_type.id] = captcha_type

    def add_solver(self, cls: Type, source: str = "builtin") -> None:
        type_id = getattr(cls, "type_id", "")
        key = getattr(cls, "key", "")
        if not type_id or not key:
            logger.warning("忽略缺少 type_id/key 的 Solver：%r", cls)
            return
        variants: Sequence[str] = getattr(cls, "VARIANTS", ("otsu",)) or ("otsu",)
        priors: Dict[str, float] = getattr(cls, "PRIORS", {}) or {}
        default_prior = float(getattr(cls, "prior", 0.5))
        for variant in variants:
            spec = SolverSpec(
                type_id=type_id,
                key=key,
                variant=variant,
                prior=float(priors.get(variant, default_prior)),
                cls=cls,
                source=source,
            )
            if spec.full_id in self._seen:
                logger.warning("方案重复注册，后者覆盖：%s（%s）", spec.full_id, source)
                self._specs = [item for item in self._specs if item.full_id != spec.full_id]
            self._seen[spec.full_id] = spec
            self._specs.append(spec)
        if type_id not in self._types:
            self._types[type_id] = CaptchaType(
                id=type_id,
                name=type_id,
                description="插件注册但未声明元信息的类型",
                inputs=(),
                output="",
            )
            logger.warning("类型 %s 没有元信息，已用占位条目补上", type_id)

    def types(self) -> Dict[str, CaptchaType]:
        return dict(self._types)

    def specs(
        self,
        type_id: Optional[str] = None,
        keys: Optional[Iterable[str]] = None,
        variants: Optional[Iterable[str]] = None,
    ) -> List[SolverSpec]:
        key_set = set(keys) if keys else None
        variant_set = set(variants) if variants else None
        result = []
        for spec in self._specs:
            if type_id and spec.type_id != type_id:
                continue
            if key_set and spec.key not in key_set and spec.id not in key_set:
                continue
            if variant_set and spec.variant not in variant_set:
                continue
            result.append(spec)
        return result

    def find(self, type_id: str, key: str) -> List[SolverSpec]:
        return [spec for spec in self._specs if spec.type_id == type_id and spec.key == key]

    def sources(self) -> List[str]:
        return sorted({spec.source for spec in self._specs})


_CURRENT: Optional[Registry] = None


def register_solver(cls: Type) -> Type:
    """类装饰器：把 Solver 登记到"当前正在构建"的注册表。"""
    if _CURRENT is None:
        raise RuntimeError("register_solver 必须在 discover() 期间调用")
    _CURRENT.add_solver(cls)
    return cls


def register_type(captcha_type: CaptchaType) -> CaptchaType:
    if _CURRENT is None:
        raise RuntimeError("register_type 必须在 discover() 期间调用")
    _CURRENT.add_type(captcha_type)
    return captcha_type


def _import_builtin() -> None:
    package = importlib.import_module("solvers")
    for info in pkgutil.walk_packages(package.__path__, prefix="solvers."):
        name = info.name
        if name in _SKIP_MODULES or info.ispkg:
            continue
        try:
            if name in sys.modules:
                importlib.reload(sys.modules[name])
            else:
                importlib.import_module(name)
        except Exception as exc:  # 插件级故障只影响自身
            logger.error("加载内置方案失败 %s：%s", name, exc)


def _import_entry_points() -> None:
    try:
        entries = importlib.metadata.entry_points(group="captchaforge.solvers")
    except TypeError:  # 3.9 及以下的旧接口
        entries = importlib.metadata.entry_points().get("captchaforge.solvers", [])  # type: ignore[attr-defined]
    for entry in entries:
        try:
            loaded = entry.load()
        except Exception as exc:
            logger.error("加载 entry_point 失败 %s：%s", entry.name, exc)
            continue
        candidates = loaded if isinstance(loaded, (list, tuple)) else getattr(loaded, "SOLVERS", [loaded])
        for cls in candidates:
            if isinstance(cls, type):
                _CURRENT.add_solver(cls, source=f"entry_point:{entry.name}")  # type: ignore[union-attr]


def _import_plugin_dirs(dirs: Iterable[Path]) -> None:
    for directory in dirs:
        path = Path(directory)
        if not path.is_dir():
            logger.warning("插件目录不存在，已跳过：%s", path)
            continue
        files = sorted(path.glob("*.py")) + sorted(path.glob("*/plugin.py"))
        for file_path in files:
            if file_path.name.startswith("_"):
                continue
            module_name = f"captchaforge_plugin_{next(_PLUGIN_COUNTER)}_{file_path.stem}"
            try:
                spec = importlib.util.spec_from_file_location(module_name, file_path)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
            except Exception as exc:
                logger.error("加载插件失败 %s：%s", file_path, exc)
                continue
            for captcha_type in getattr(module, "TYPES", []) or []:
                _CURRENT.add_type(captcha_type)  # type: ignore[union-attr]
            for cls in getattr(module, "SOLVERS", []) or []:
                if isinstance(cls, type):
                    _CURRENT.add_solver(cls, source=f"plugin:{file_path.name}")  # type: ignore[union-attr]
            logger.info("已加载插件：%s", file_path)


def discover(plugin_dirs: Iterable[Path] = ()) -> Registry:
    """重建注册表：内置 → entry_points → 插件目录。"""
    global _CURRENT
    registry = Registry()
    _CURRENT = registry
    try:
        _import_builtin()
        _import_entry_points()
        _import_plugin_dirs(plugin_dirs)
    finally:
        _CURRENT = None
    logger.info(
        "注册表就绪：%d 个类型，%d 个方案组合，来源=%s",
        len(registry.types()),
        len(registry.specs()),
        registry.sources(),
    )
    return registry
