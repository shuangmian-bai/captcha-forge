"""测试夹具：全部用临时数据目录，跑完即丢，不污染仓库里的 data/。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import Settings  # noqa: E402
from core.registry import discover  # noqa: E402
from service.datasets import DatasetStore  # noqa: E402
from service.dispatcher import Dispatcher  # noqa: E402
from service.store import ModelStore  # noqa: E402


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    cfg = Settings.from_env(
        {
            "CAPTCHA_DATA_DIR": str(tmp_path / "data"),
            "CAPTCHA_VIEW_DIR": str(tmp_path / "view"),
            "CAPTCHA_PLUGIN_DIRS": str(ROOT / "plugins"),
            "CAPTCHA_PATH_ROOTS": str(tmp_path / "data"),
            "CAPTCHA_SOLVE_TIMEOUT_MS": "5000",
        }
    )
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.sets_dir.mkdir(parents=True, exist_ok=True)
    return cfg


@pytest.fixture()
def registry(settings):
    return discover(settings.plugin_dirs)


@pytest.fixture()
def models(settings):
    return ModelStore(settings.models_dir)


@pytest.fixture()
def datasets(settings):
    return DatasetStore(settings.sets_dir)


@pytest.fixture()
def dispatcher(registry, models, settings):
    instance = Dispatcher(registry, models, settings)
    yield instance
    instance.close()


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(20261122)
