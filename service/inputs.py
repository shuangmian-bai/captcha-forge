"""输入解码：URL / base64 / 本地路径 / 上传字节 四种来源统一成 numpy 数组。

通道约定：无透明通道的图统一转 RGB（HxWx3）；带透明通道的图（如滑块拼图块
RGBA PNG）保留 RGBA（HxWx4），否则 alpha 轮廓会在解码阶段被抹掉，滑块拼图
方案无从对齐。需要灰度/RGB 的方案由 core.imaging 统一只取 [:3]。

安全边界（这类接口最容易被拿来读服务器文件）
    - 路径必须落在 CAPTCHA_PATH_ROOTS（默认只有 data/）之内，用 realpath 前缀校验，
      软链接指向外部同样会被挡；
    - URL 拉取默认关闭（CAPTCHA_ALLOW_URL_FETCH），开启后限制协议、超时与体积；
    - 解码后统一转 RGB，超过 CAPTCHA_MAX_IMAGE_SIDE 直接拒绝（防止解压炸弹拖垮进程）。
"""

from __future__ import annotations

import base64
import binascii
import ipaddress
import io
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Mapping, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from core.config import Settings
from core.errors import InvalidRequestError
from core.log import get_logger

logger = get_logger("service.inputs")

ImageRef = Union[str, Mapping[str, str]]


def _decode_base64(raw: str) -> bytes:
    payload = raw.strip()
    if payload.startswith("data:"):
        _, _, payload = payload.partition(",")
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidRequestError(f"base64 解码失败：{exc}", code="bad_image") from exc


def _read_path(raw: str, settings: Settings) -> bytes:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    resolved = candidate.resolve()
    roots = [root.resolve() for root in settings.path_roots] or [settings.data_dir.resolve()]
    if not any(str(resolved).startswith(str(root)) for root in roots):
        raise InvalidRequestError(
            "路径不在允许的根目录内（CAPTCHA_PATH_ROOTS）：" + str(resolved), code="path_denied"
        )
    if not resolved.is_file():
        raise InvalidRequestError("文件不存在：" + str(resolved), code="path_missing")
    size = resolved.stat().st_size
    if size > settings.max_image_bytes:
        raise InvalidRequestError(f"文件过大：{size} 字节", code="image_too_large")
    return resolved.read_bytes()


def _url_host_allowed(host: str, settings: Settings) -> bool:
    """SSRF 防护：默认拒绝内网/保留/链路本地地址，只放行公网可解析主机。

    实现：先尝试把 host 解析成 IP，命中内网/保留段即拒；解析不出 IP 的域名
    （或显式开启 CAPTCHA_URL_ALLOW_PRIVATE）放行——本地测试环境需要连内网
    地址时用开关放开，公网部署保持默认即可。
    """
    if settings.url_allow_private:
        return True
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except OSError:
        return True  # 解析失败交由后续连接阶段报错，不做域名猜测
    for info in infos:
        ip = info[4][0]
        try:
            parsed = ipaddress.ip_address(ip)
        except ValueError:
            return False
        if parsed.is_private or parsed.is_loopback or parsed.is_link_local or parsed.is_reserved or parsed.is_multicast:
            return False
    return True


class _CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """逐跳校验重定向目标的 SSRF 防护：每一跳都做主机白名单检查。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        self.hops += 1
        if self.hops > self.settings.url_max_redirects:
            raise InvalidRequestError("重定向次数超出上限", code="url_failed")
        host = urllib.parse.urlsplit(newurl).netloc
        if not _url_host_allowed(host, self.settings):
            raise InvalidRequestError("重定向目标不在内网放行范围（CAPTCHA_URL_ALLOW_PRIVATE）", code="url_denied")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_url(raw: str, settings: Settings) -> bytes:
    if not settings.allow_url_fetch:
        raise InvalidRequestError("未开启 URL 拉取（CAPTCHA_ALLOW_URL_FETCH=1）", code="url_disabled")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise InvalidRequestError("只支持 http/https URL", code="bad_url")
    if not parsed.netloc:
        raise InvalidRequestError("URL 缺少主机名", code="bad_url")
    host = urllib.parse.urlsplit(raw).hostname or ""
    if not _url_host_allowed(host, settings):
        raise InvalidRequestError("URL 主机不在内网放行范围（CAPTCHA_URL_ALLOW_PRIVATE）", code="url_denied")

    opener = urllib.request.build_opener(_CheckedRedirectHandler(settings))
    try:
        with opener.open(  # noqa: S310 - 协议与主机均已校验
            urllib.request.Request(raw, headers={"User-Agent": "captcha-forge/0.1"}),
            timeout=settings.url_timeout_s,
        ) as response:
            data = response.read(settings.max_image_bytes + 1)
    except InvalidRequestError:
        raise
    except urllib.error.HTTPError as exc:
        raise InvalidRequestError(f"URL 拉取失败：HTTP {exc.code}", code="url_failed") from exc
    except OSError as exc:
        raise InvalidRequestError(f"URL 拉取失败：{exc}", code="url_failed") from exc
    if len(data) > settings.max_image_bytes:
        raise InvalidRequestError("远程图片超过体积上限", code="image_too_large")
    return data


def _normalize_ref(ref: ImageRef) -> ImageRef:
    """把 pydantic 模型（api.schemas.ImageRef）降级成普通映射。

    路由层用 pydantic 校验形状，service 层只认 dict/str——不做这层转换，
    在 HTTP 调用里就会走进"引用类型不支持"的分支（实测踩过）。
    """
    dump = getattr(ref, "model_dump", None)
    if callable(dump):
        return {key: value for key, value in dump().items() if value is not None}
    return ref


def load_image_bytes(data: bytes, settings: Settings) -> np.ndarray:
    """把原始图片字节解码成 HxWx3（RGB）或 HxWx4（RGBA）uint8（multipart 上传入口用）。

    与 load_image 共用同一套体积/尺寸/格式校验，保证"上传文件"与"引用解码"
    两条路径的语义完全一致——避免上传入口漏检解压炸弹。
    """
    if len(data) > settings.max_image_bytes:
        raise InvalidRequestError(f"图片超过体积上限 {settings.max_image_bytes} 字节", code="image_too_large")
    try:
        with Image.open(io.BytesIO(data)) as handle:
            handle.load()
            if max(handle.size) > settings.max_image_side:
                raise InvalidRequestError(
                    f"图片边长超过上限 {settings.max_image_side}：{handle.size}", code="image_too_large"
                )
            # 有 alpha 的图（RGBA/LA/调色板透明度）保留 alpha 通道；其余照旧转 RGB，
            # 不改变既有三类验证码的输入契约（测试里断言 RGB 图仍是 HxWx3）
            keep_alpha = handle.mode in ("RGBA", "LA", "PA") or "transparency" in handle.info
            image = np.asarray(handle.convert("RGBA" if keep_alpha else "RGB"), dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise InvalidRequestError("无法识别的图片格式", code="bad_image") from exc
    except OSError as exc:
        raise InvalidRequestError(f"图片解码失败：{exc}", code="bad_image") from exc
    return image


def load_image(ref: ImageRef, settings: Settings) -> np.ndarray:
    """把一个图像引用解码成 HxWx3（RGB）或 HxWx4（RGBA）uint8。"""
    ref = _normalize_ref(ref)
    if isinstance(ref, str):
        data = _decode_base64(ref)
    elif isinstance(ref, Mapping):
        if ref.get("b64"):
            data = _decode_base64(str(ref["b64"]))
        elif ref.get("path"):
            data = _read_path(str(ref["path"]), settings)
        elif ref.get("url"):
            data = _fetch_url(str(ref["url"]), settings)
        else:
            raise InvalidRequestError("图像引用需要 b64/path/url 之一", code="bad_image_ref")
    else:
        raise InvalidRequestError("图像引用类型不支持", code="bad_image_ref")
    return load_image_bytes(data, settings)


def load_images(refs: Mapping[str, ImageRef], settings: Settings) -> Dict[str, np.ndarray]:
    if not isinstance(refs, Mapping) or not refs:
        raise InvalidRequestError("images 不能为空", code="bad_images")
    return {name: load_image(ref, settings) for name, ref in refs.items()}


def load_images_bytes(payloads: Mapping[str, bytes], settings: Settings) -> Dict[str, np.ndarray]:
    """把 {输入名: 原始字节} 解码成图像（multipart 上传入口用）。

    字段名必须与类型的 inputs 一致，缺失必填项在路由层校验；这里只负责
    逐张解码，任何一张失败即整体失败（避免"半张图跑一半方案"的歧义）。
    """
    if not isinstance(payloads, Mapping) or not payloads:
        raise InvalidRequestError("上传文件不能为空", code="bad_images")
    return {name: load_image_bytes(data, settings) for name, data in payloads.items()}
