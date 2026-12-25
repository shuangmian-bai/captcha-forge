"""输入解码测试：base64 / URL / 上传字节 四条通道 + 安全边界。"""

from __future__ import annotations

import base64
import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Tuple

import numpy as np
import pytest
from PIL import Image

from core.config import Settings
from core.errors import InvalidRequestError
from service.inputs import load_image, load_image_bytes, load_images_bytes

from .helpers import block_puzzle_pair, click_pair


def _png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _data_uri(array: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(array)).decode("ascii")


def _png_server() -> Tuple[HTTPServer, str]:
    """起一个本地 HTTP 服务，GET /captcha.png 返回一张 PNG，用于 URL 拉取测试。"""
    payload = _png_bytes(click_pair((50, 20))[0])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/captcha.png":
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args):  # 静音
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/captcha.png"


@pytest.fixture()
def url_settings(settings: Settings) -> Settings:
    settings.allow_url_fetch = True
    settings.url_allow_private = True  # 测试用本地回环地址
    return settings


def test_base64_raw_and_data_uri(settings):
    image, _ = click_pair((50, 20))
    raw = base64.b64encode(_png_bytes(image)).decode("ascii")
    assert load_image(raw, settings).shape == image.shape
    assert load_image(_data_uri(image), settings).shape == image.shape


def test_base64_bad_payload_is_400(settings):
    with pytest.raises(InvalidRequestError):
        load_image("!!!not-base64!!!", settings)


def test_load_image_bytes_roundtrip(settings):
    image, _ = click_pair((50, 20))
    array = load_image_bytes(_png_bytes(image), settings)
    assert array.shape == image.shape and array.dtype == np.uint8


def test_load_image_bytes_rejects_non_image(settings):
    with pytest.raises(InvalidRequestError):
        load_image_bytes(b"not an image at all", settings)


def test_load_images_bytes_multi(settings):
    image, target = click_pair((50, 20))
    loaded = load_images_bytes({"image": _png_bytes(image), "target": _png_bytes(target)}, settings)
    assert set(loaded) == {"image", "target"}


def test_load_image_bytes_keeps_alpha_for_puzzle_piece(settings):
    """带透明通道的拼图块保留 RGBA，无透明通道的图仍是 RGB——两条契约互不影响。"""
    _, piece = block_puzzle_pair()
    rgba = load_image_bytes(_png_bytes(piece), settings)
    assert rgba.shape == piece.shape and rgba.shape[2] == 4
    assert rgba[..., 3].any()
    image, _ = click_pair((50, 20))
    rgb = load_image_bytes(_png_bytes(image), settings)
    assert rgb.shape == image.shape and rgb.shape[2] == 3


def test_url_fetch_enabled(url_settings):
    server, url = _png_server()
    try:
        array = load_image({"url": url}, url_settings)
        assert array.ndim == 3 and array.shape[2] == 3
    finally:
        server.shutdown()


def test_url_fetch_disabled_is_400(settings):
    settings.allow_url_fetch = False
    with pytest.raises(InvalidRequestError) as exc:
        load_image({"url": "http://127.0.0.1:1/x.png"}, settings)
    assert exc.value.code == "url_disabled"


def test_url_ssrf_blocks_private_by_default(settings):
    """默认不放行内网：即使开启 URL 拉取，回环地址也应被 SSRF 防护拒绝。"""
    settings.allow_url_fetch = True
    settings.url_allow_private = False
    with pytest.raises(InvalidRequestError) as exc:
        load_image({"url": "http://127.0.0.1:8000/x.png"}, settings)
    assert exc.value.code == "url_denied"


def test_url_bad_scheme_is_400(url_settings):
    with pytest.raises(InvalidRequestError) as exc:
        load_image({"url": "file:///etc/passwd"}, url_settings)
    assert exc.value.code == "bad_url"


def test_path_outside_roots_is_denied(settings):
    with pytest.raises(InvalidRequestError) as exc:
        load_image({"path": "/etc/passwd"}, settings)
    assert exc.value.code == "path_denied"
