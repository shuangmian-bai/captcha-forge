"""路由依赖：应用状态与可选鉴权。"""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from fastapi import Header, Request

from core.config import Settings
from core.errors import UnauthorizedError
from core.registry import Registry


@dataclass
class AppState:
    settings: Settings
    registry: Registry
    models: object
    datasets: object
    dispatcher: object
    tasks: object
    started_at: datetime
    version: str


def get_state(request: Request) -> AppState:
    return request.app.state.ctx


def require_token(
    request: Request,
    x_api_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
) -> None:
    """配置了 CAPTCHA_API_TOKEN 时校验；没配置就放行本地开发（README 已标注）。"""
    expected = request.app.state.ctx.settings.api_token
    if not expected:
        return
    supplied = x_api_token or ""
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise UnauthorizedError("鉴权失败：缺少或错误的 API Token", code="unauthorized")
