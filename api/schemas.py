"""请求/响应模型（pydantic）。这里只做形状校验，语义校验在 service 层。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class ImageRef(BaseModel):
    """图像引用：三选一。b64 支持裸串与 data URI。"""

    model_config = ConfigDict(extra="forbid")

    b64: Optional[str] = Field(None, description="base64 或 data URI")
    path: Optional[str] = Field(None, description="服务器本地路径，必须落在 CAPTCHA_PATH_ROOTS 内")
    url: Optional[str] = Field(None, description="http/https 地址，需开启 CAPTCHA_ALLOW_URL_FETCH")


class SolveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = Field(..., min_length=1, max_length=64, description="验证码类型 id，见 /api/v1/catalog")
    images: Dict[str, Union[str, ImageRef]] = Field(..., min_length=1, description="输入图，键名见类型的 inputs")
    top_k: int = Field(3, ge=1, le=10)
    min_score: float = Field(0.0, ge=0.0, le=1.0)
    solvers: Optional[List[str]] = Field(None, description="只跑这些方案（id 或 key）")
    variants: Optional[List[str]] = Field(None, description="只跑这些预处理变体")
    expect: int = Field(1, ge=1, le=6, description="点选类：期望返回的点数")
    timeout_ms: Optional[int] = Field(None, ge=100, le=120000, description="总预算，默认取配置")
    hints: Dict[str, Any] = Field(default_factory=dict, description="提示（只用于诊断展示）")


class BatchSolveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: List[SolveBody] = Field(..., min_length=1, max_length=200)
    stop_on_error: bool = Field(True, description="单条失败后是否终止整批")


class TrainBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = Field(..., min_length=1, max_length=64)
    solver: str = Field(..., min_length=1, max_length=64)
    dataset: str = Field(..., min_length=1, max_length=64)
    variant: Optional[str] = Field(None, description="留空则训练该方案声明的全部变体")
    activate: bool = Field(True)


class SampleBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(..., min_length=1, max_length=64)
    type: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=64)
    image: Union[str, ImageRef]
    meta: Dict[str, Any] = Field(default_factory=dict)


class FeedbackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = Field(..., min_length=1, max_length=64)
    chosen: Dict[str, Any] = Field(..., description="使用者最终采用的答案 payload")
    expected: Optional[Dict[str, Any]] = Field(None, description="若知道正确答案就填，用于评估")
    solvers: List[str] = Field(default_factory=list)
    variant: Optional[str] = None
    comment: str = Field("", max_length=500)


class ApiError(BaseModel):
    ok: bool = False
    code: str
    detail: str
