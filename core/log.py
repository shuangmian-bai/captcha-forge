"""日志初始化与获取。

统一格式，一处配置；不靠 print 输出运行态信息（全局规则第 21 条）。
"""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s %(levelname)-7s %(name)-28s %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED = False


def configure_logging(level: str = "INFO") -> None:
    """幂等配置根 logger；重复调用只调整级别。"""
    global _CONFIGURED
    root = logging.getLogger()
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    if not _CONFIGURED:
        handler = logging.StreamHandler(stream=sys.stderr)  # 日志走 stderr，stdout 留给 CLI 的结构化输出
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        root.handlers = [handler]
        _CONFIGURED = True
    root.setLevel(numeric)
    logging.getLogger("uvicorn.access").setLevel(max(numeric, logging.WARNING))


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
