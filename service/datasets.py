"""数据集管理：标注样本按"集"存放，训练按集读取。

目录形态
    data/sets/<set>/labels.jsonl     # 每行 {"file","label","type","meta"}
    data/sets/<set>/images/*.png     # 图片与标签同集存放，移动整目录即可迁移

设计取舍
    没有上数据库：样本量在几万级以内，jsonl 追加写入最简单、最可审计，
    也方便人工用编辑器修错标（一行一条，坏了只丢一行）。
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from core.chartrain import TrainSample
from core.errors import InvalidRequestError, NotFoundError
from core.log import get_logger

logger = get_logger("service.datasets")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _check_name(name: str, kind: str) -> str:
    if not name or not _NAME_RE.match(name):
        raise InvalidRequestError(f"{kind} 名称非法：只允许字母数字与 . _ -，长度 1-64")
    return name


@dataclass
class DatasetInfo:
    name: str
    count: int
    types: Dict[str, int]
    updated_at: str

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "count": self.count,
            "types": self.types,
            "updated_at": self.updated_at,
        }


class DatasetStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def set_dir(self, name: str) -> Path:
        return self.root / _check_name(name, "数据集")

    def labels_file(self, name: str) -> Path:
        return self.set_dir(name) / "labels.jsonl"

    def list_sets(self) -> List[Dict]:
        result: List[Dict] = []
        if not self.root.is_dir():
            return result
        for child in sorted(self.root.iterdir()):
            if not child.is_dir():
                continue
            info = self._summarize(child)
            if info:
                result.append(info.to_dict())
        return result

    def _summarize(self, directory: Path) -> Optional[DatasetInfo]:
        labels = directory / "labels.jsonl"
        if not labels.is_file():
            return None
        count = 0
        types: Dict[str, int] = {}
        for line in labels.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            count += 1
            type_id = str(item.get("type", "unknown"))
            types[type_id] = types.get(type_id, 0) + 1
        updated = datetime.fromtimestamp(labels.stat().st_mtime).isoformat(timespec="seconds")
        return DatasetInfo(directory.name, count, types, updated)

    def append_sample(
        self,
        set_name: str,
        type_id: str,
        label: str,
        image_bytes: bytes,
        meta: Optional[Dict] = None,
    ) -> Dict:
        """追加一条标注样本；图片与标签在同一次调用里落盘。"""
        directory = self.set_dir(set_name)
        images_dir = directory / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        file_name = f"{stamp}.png"
        (images_dir / file_name).write_bytes(image_bytes)
        record = {
            "file": f"images/{file_name}",
            "label": str(label),
            "type": type_id,
            "meta": meta or {},
            "added_at": datetime.now().isoformat(timespec="seconds"),
        }
        with self._lock:
            with (directory / "labels.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def load_samples(self, set_name: str, type_id: Optional[str] = None) -> List[TrainSample]:
        directory = self.set_dir(set_name)
        labels = directory / "labels.jsonl"
        if not labels.is_file():
            raise NotFoundError(f"数据集不存在或没有 labels.jsonl：{set_name}")
        samples: List[TrainSample] = []
        for line in labels.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                logger.warning("跳过损坏的标签行：%s", line[:80])
                continue
            if type_id and record.get("type") != type_id:
                continue
            image_path = (directory / str(record.get("file", ""))).resolve()
            if not str(image_path).startswith(str(directory.resolve())):
                logger.warning("标签行指向集外路径，已跳过：%s", image_path)
                continue
            if not image_path.is_file():
                logger.warning("图片缺失，已跳过：%s", image_path)
                continue
            try:
                with Image.open(image_path) as handle:
                    array = np.asarray(handle.convert("RGB"), dtype=np.uint8)
            except OSError as exc:
                logger.warning("图片读取失败 %s：%s", image_path, exc)
                continue
            samples.append(
                TrainSample(
                    image=array,
                    label=str(record.get("label", "")),
                    meta={"file": record.get("file"), "source": record.get("meta", {})},
                )
            )
        return samples
