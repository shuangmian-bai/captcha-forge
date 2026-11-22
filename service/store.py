"""模型库：每个 (类型, 方案, 变体) 一份子模，可并存多个版本。

目录形态
    data/models/<type>/<key>/<variant>/active.json          # {"version": "20261122-190500"}
    data/models/<type>/<key>/<variant>/<version>/model.npz  # 模板库
    data/models/<type>/<key>/<variant>/<version>/meta.json  # 训练元信息与指标

为什么要 active.json 而不是"取最新目录"：
    训练失败或对照实验时会有更新的目录但不是要用的那个；
    显式激活才让"线上跑的是哪一份"可查、可回滚（直接把 active.json 指回旧版本）。
"""

from __future__ import annotations

import json
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from core.log import get_logger
from core.templates import TemplatePack

logger = get_logger("service.store")

_SAFE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-+")


def _safe(part: str) -> str:
    """路径片段白名单校验：防止 set/type/variant 拼出 ../ 之类。"""
    if not part or any(ch not in _SAFE_CHARS for ch in part):
        raise ValueError(f"非法的路径片段：{part!r}")
    return part


@dataclass
class ModelInfo:
    type_id: str
    key: str
    variant: str
    version: str
    active: bool
    meta: Dict

    def to_dict(self) -> Dict:
        return {
            "type": self.type_id,
            "solver": self.key,
            "variant": self.variant,
            "version": self.version,
            "active": self.active,
            "meta": self.meta,
        }


class ModelStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[str, str, str], Tuple[str, TemplatePack]] = {}

    # ---- 路径 ----
    def solver_dir(self, type_id: str, key: str, variant: str) -> Path:
        return self.root / _safe(type_id) / _safe(key) / _safe(variant)

    def _active_file(self, type_id: str, key: str, variant: str) -> Path:
        return self.solver_dir(type_id, key, variant) / "active.json"

    # ---- 读 ----
    def active_version(self, type_id: str, key: str, variant: str) -> Optional[str]:
        path = self._active_file(type_id, key, variant)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("读取 active.json 失败 %s：%s", path, exc)
            return None
        version = str(payload.get("version", "")).strip()
        return version or None

    def load(self, type_id: str, key: str, variant: str) -> Optional[TemplatePack]:
        version = self.active_version(type_id, key, variant)
        if not version:
            return None
        cache_key = (type_id, key, variant)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and cached[0] == version:
                return cached[1]
        model_file = self.solver_dir(type_id, key, variant) / version / "model.npz"
        if not model_file.is_file():
            logger.warning("模型文件缺失：%s", model_file)
            return None
        try:
            pack = TemplatePack.load(model_file)
        except Exception as exc:  # 模型损坏不应拖垮整个服务
            logger.error("加载模型失败 %s：%s", model_file, exc)
            return None
        with self._lock:
            self._cache[cache_key] = (version, pack)
        return pack

    def load_meta(self, type_id: str, key: str, variant: str) -> Dict:
        version = self.active_version(type_id, key, variant)
        if not version:
            return {}
        path = self.solver_dir(type_id, key, variant) / version / "meta.json"
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def versions(self, type_id: str, key: str, variant: str) -> List[Dict]:
        base = self.solver_dir(type_id, key, variant)
        if not base.is_dir():
            return []
        active = self.active_version(type_id, key, variant)
        result = []
        for child in sorted(base.iterdir(), reverse=True):
            if not child.is_dir():
                continue
            meta_path = child / "meta.json"
            meta = {}
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    meta = {}
            result.append(
                {
                    "version": child.name,
                    "active": child.name == active,
                    "meta": meta,
                }
            )
        return result

    def list_models(self) -> List[Dict]:
        models: List[Dict] = []
        if not self.root.is_dir():
            return models
        for type_dir in sorted(self.root.iterdir()):
            if not type_dir.is_dir():
                continue
            for key_dir in sorted(type_dir.iterdir()):
                if not key_dir.is_dir():
                    continue
                for variant_dir in sorted(key_dir.iterdir()):
                    if not variant_dir.is_dir():
                        continue
                    active = self.active_version(type_dir.name, key_dir.name, variant_dir.name)
                    if not active:
                        continue
                    models.append(
                        ModelInfo(
                            type_id=type_dir.name,
                            key=key_dir.name,
                            variant=variant_dir.name,
                            version=active,
                            active=True,
                            meta=self.load_meta(type_dir.name, key_dir.name, variant_dir.name),
                        ).to_dict()
                    )
        return models

    # ---- 写 ----
    def save(self, type_id: str, key: str, variant: str, artifacts: Dict[str, bytes], meta: Dict) -> str:
        """落盘一次训练产物，返回版本号（不自动激活）。"""
        version = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = self.solver_dir(type_id, key, variant) / version
        target.mkdir(parents=True, exist_ok=True)
        for name, payload in artifacts.items():
            file_path = target / _safe(name)
            file_path.write_bytes(payload)
        (target / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("模型已保存：%s/%s/%s/%s", type_id, key, variant, version)
        return version

    def activate(self, type_id: str, key: str, variant: str, version: str) -> None:
        directory = self.solver_dir(type_id, key, variant) / version
        if not directory.is_dir():
            raise FileNotFoundError(f"版本不存在：{version}")
        self._active_file(type_id, key, variant).write_text(
            json.dumps({"version": version, "activated_at": datetime.now().isoformat(timespec="seconds")}),
            encoding="utf-8",
        )
        with self._lock:
            self._cache.pop((type_id, key, variant), None)
        logger.info("模型已激活：%s/%s/%s -> %s", type_id, key, variant, version)

    def prune(self, type_id: str, key: str, variant: str, keep: int = 5) -> List[str]:
        """只保留最近 keep 个版本（活动版本永不删除），返回删掉的版本号。"""
        versions = self.versions(type_id, key, variant)
        removed: List[str] = []
        for item in versions[keep:]:
            if item["active"]:
                continue
            shutil.rmtree(self.solver_dir(type_id, key, variant) / item["version"], ignore_errors=True)
            removed.append(item["version"])
        return removed

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()
