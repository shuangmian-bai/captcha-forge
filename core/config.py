"""配置加载：唯一配置源 config/.env，真实环境变量优先。

职责
    把运行参数收敛到一处，供 api/ service/ solvers/ 读取。

设计依据（全局规则「配置与环境唯一」）
    - 一个应用只认一份配置：这里是唯一入口，不做"再复制一份到别处"；
    - 敏感项（CAPTCHA_API_TOKEN）只允许来自环境变量或 .env，.env 本身不入库；
    - 代码默认值只覆盖非敏感项（端口、超时、尺寸上限），敏感项默认是空。

读取优先级
    真实环境变量 > config/.env > 这里写死的默认值。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / "config" / ".env"


def parse_env_file(path: Path) -> Dict[str, str]:
    """解析极简 .env：KEY=VALUE，支持 # 注释、行内引号、空行。

    不引入第三方库（类型分册要求标准库自解析），也不支持多行值——
    配置项只允许是标量，避免"配置文件里再写一段配置"。
    """
    result: Dict[str, str] = {}
    if not path.is_file():
        return result
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            result[key] = value
    return result


def _split_list(raw: str) -> List[str]:
    return [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]


def _as_bool(raw: str, default: bool = False) -> bool:
    if raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "y"}


def _as_int(raw: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


@dataclass
class Settings:
    """运行期配置快照（不可变语义：改配置请改 .env 后重启）。"""

    host: str = "127.0.0.1"
    port: int = 8000
    api_token: str = ""
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    view_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "view")
    plugin_dirs: List[Path] = field(default_factory=list)
    path_roots: List[Path] = field(default_factory=list)
    allow_url_fetch: bool = False
    url_timeout_s: int = 5
    url_max_redirects: int = 5
    url_allow_private: bool = False
    max_image_bytes: int = 4 * 1024 * 1024
    max_image_side: int = 4096
    solve_timeout_ms: int = 8000
    worker_count: int = 8
    task_history: int = 100
    cors_origins: List[str] = field(default_factory=list)
    log_level: str = "INFO"
    env_source: str = "defaults"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def sets_dir(self) -> Path:
        return self.data_dir / "sets"

    @property
    def feedback_file(self) -> Path:
        return self.data_dir / "feedback.jsonl"

    @classmethod
    def from_env(cls, env: Mapping[str, str], source: str = "env") -> "Settings":
        def path_value(key: str, default: Path) -> Path:
            raw = env.get(key, "").strip()
            if not raw:
                return default
            candidate = Path(raw).expanduser()
            return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)

        settings = cls()
        settings.host = env.get("CAPTCHA_HOST", settings.host).strip() or settings.host
        settings.port = _as_int(env.get("CAPTCHA_PORT", ""), settings.port, 1, 65535)
        settings.api_token = env.get("CAPTCHA_API_TOKEN", "").strip()
        settings.data_dir = path_value("CAPTCHA_DATA_DIR", settings.data_dir)
        settings.view_dir = path_value("CAPTCHA_VIEW_DIR", settings.view_dir)
        raw_plugins = env.get("CAPTCHA_PLUGIN_DIRS", "").strip()
        dirs = _split_list(raw_plugins) if raw_plugins else ["plugins"]
        settings.plugin_dirs = [
            (Path(item).expanduser() if Path(item).is_absolute() else PROJECT_ROOT / item)
            for item in dirs
        ]
        raw_roots = env.get("CAPTCHA_PATH_ROOTS", "").strip()
        roots = _split_list(raw_roots) if raw_roots else ["data"]
        settings.path_roots = [
            (Path(item).expanduser() if Path(item).is_absolute() else PROJECT_ROOT / item) for item in roots
        ]
        settings.allow_url_fetch = _as_bool(env.get("CAPTCHA_ALLOW_URL_FETCH", ""), False)
        settings.url_timeout_s = _as_int(env.get("CAPTCHA_URL_TIMEOUT_S", ""), settings.url_timeout_s, 1, 60)
        settings.url_max_redirects = _as_int(
            env.get("CAPTCHA_URL_MAX_REDIRECTS", ""), settings.url_max_redirects, 0, 20
        )
        settings.url_allow_private = _as_bool(env.get("CAPTCHA_URL_ALLOW_PRIVATE", ""), False)
        settings.max_image_bytes = _as_int(
            env.get("CAPTCHA_MAX_IMAGE_BYTES", ""), settings.max_image_bytes, 1024, 64 * 1024 * 1024
        )
        settings.max_image_side = _as_int(
            env.get("CAPTCHA_MAX_IMAGE_SIDE", ""), settings.max_image_side, 16, 16384
        )
        settings.solve_timeout_ms = _as_int(
            env.get("CAPTCHA_SOLVE_TIMEOUT_MS", ""), settings.solve_timeout_ms, 100, 120000
        )
        settings.worker_count = _as_int(env.get("CAPTCHA_WORKERS", ""), settings.worker_count, 1, 64)
        settings.task_history = _as_int(env.get("CAPTCHA_TASK_HISTORY", ""), settings.task_history, 10, 1000)
        settings.cors_origins = _split_list(env.get("CAPTCHA_CORS_ORIGINS", ""))
        settings.log_level = (env.get("CAPTCHA_LOG_LEVEL", settings.log_level) or "INFO").upper()
        settings.env_source = source
        return settings


def load_settings(env_file: Optional[Path] = None) -> Settings:
    """按优先级合并真实环境变量与 .env 文件。"""
    path = env_file or Path(os.environ.get("CAPTCHA_ENV_FILE", str(DEFAULT_ENV_FILE)))
    file_values = parse_env_file(path)
    merged: Dict[str, str] = dict(file_values)
    for key, value in os.environ.items():
        if key.startswith("CAPTCHA_"):
            merged[key] = value
    source = "environment+.env" if file_values else "environment"
    return Settings.from_env(merged, source=source)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def reset_settings_cache() -> None:
    """测试与热重载用：丢掉缓存，下次 get_settings() 重新读。"""
    get_settings.cache_clear()
