"""统一异常：带 HTTP 语义的错误码，由 api 层转成响应。"""

from __future__ import annotations


class CaptchaError(Exception):
    """业务异常基类：status_code 决定 HTTP 状态，code 供客户端分支。"""

    status_code = 400
    code = "bad_request"

    def __init__(self, detail: str, *, code: str | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        if code:
            self.code = code


class InvalidRequestError(CaptchaError):
    status_code = 400
    code = "invalid_request"


class UnauthorizedError(CaptchaError):
    status_code = 401
    code = "unauthorized"


class NotFoundError(CaptchaError):
    status_code = 404
    code = "not_found"


class ConflictError(CaptchaError):
    status_code = 409
    code = "conflict"


class ModelUnavailableError(CaptchaError):
    status_code = 409
    code = "model_unavailable"


class SolverFailedError(CaptchaError):
    status_code = 500
    code = "solver_failed"
