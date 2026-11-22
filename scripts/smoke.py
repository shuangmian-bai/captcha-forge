"""冒烟：真起一个 uvicorn 进程，用真实 HTTP 请求验核心链路，跑完把进程停掉。

为什么不用 TestClient：TestClient 走进程内调用，验不出"端口、静态挂载、真实序列化"
这几类部署期问题（类型分册里"日志正常但真实请求 404"就是这么来的）。

用法
    .venv/bin/python scripts/smoke.py [--port 18080]
收尾
    脚本自己负责停进程；数据写到 .cache/smoke-data，不污染 data/。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.log import configure_logging, get_logger  # noqa: E402

logger = get_logger("scripts.smoke")


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def data_uri(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def click_pair() -> tuple:
    rng = np.random.default_rng(4)
    canvas = (rng.random((60, 140, 3)) * 40 + 150).astype(np.uint8)
    target = (rng.random((18, 18, 3)) * 200).astype(np.uint8)
    canvas[24:42, 60:78] = target
    return canvas, target


def call(base: str, path: str, body: dict | None = None, token: str = "") -> tuple:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data:
        headers["Content-Type"] = "application/json"
    if token:
        headers["X-API-Token"] = token
    request = urllib.request.Request(base + path, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8") or "{}")


def call_multipart(base: str, path: str, fields: dict, files: dict, token: str = "") -> tuple:
    """multipart/form-data 请求：fields 是普通字段，files 是 {字段名: (文件名, 字节)}。"""
    boundary = "----captchaforge-smoke-boundary"
    parts: list = []
    for key, value in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    for key, (filename, payload) in files.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: image/png\r\n\r\n".encode("utf-8")
        )
        parts.append(payload)
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    headers = {
        "Accept": "application/json",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    if token:
        headers["X-API-Token"] = token
    request = urllib.request.Request(base + path, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8") or "{}")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="CaptchaForge 冒烟")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args(argv)
    configure_logging("INFO")

    if not port_free(args.port):
        logger.error("端口 %s 已被占用，换一个（本脚本默认用高位端口避让常驻服务）", args.port)
        return 2

    data_dir = ROOT / ".cache" / "smoke-data"
    env = dict(os.environ)
    env.update(
        {
            "CAPTCHA_DATA_DIR": str(data_dir),
            "CAPTCHA_VIEW_DIR": str(ROOT / "view"),
            "CAPTCHA_API_TOKEN": "",
            "CAPTCHA_LOG_LEVEL": "WARNING",
        }
    )
    logs = ROOT / ".cache" / "smoke-server.log"
    logs.parent.mkdir(parents=True, exist_ok=True)
    handle = logs.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-u", "main.py", "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=str(ROOT),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{args.port}"
    checks: list = []
    try:
        ready = False
        for _ in range(100):
            if process.poll() is not None:
                break
            try:
                status, payload = call(base, "/api/v1/health")
                if status == 200 and payload.get("ok"):
                    ready = True
                    break
            except (urllib.error.URLError, ConnectionError):
                pass
            time.sleep(0.1)
        checks.append(("服务启动", ready, "健康检查返回 ok"))
        if not ready:
            logger.error("服务未就绪，日志见 %s", logs)
            return 1

        status, catalog = call(base, "/api/v1/catalog")
        types = sorted(item["id"] for item in catalog.get("types", []))
        checks.append(("目录", status == 200 and "click" in types, f"类型 {types}"))

        image, target = click_pair()
        status, solved = call(
            base,
            "/api/v1/solve",
            {
                "type": "click",
                "images": {"image": data_uri(image), "target": data_uri(target)},
                "top_k": 3,
            },
        )
        point = solved["results"][0]["payload"]["points"][0] if solved.get("results") else None
        near = point is not None and abs(point[0] - 69) <= 3 and abs(point[1] - 33) <= 3
        checks.append(("识别", status == 200 and near, f"点 {point}，诊断 {solved['diagnostics']['solvers_ran']} 个方案"))

        # 文件直传通道：同一张图走 multipart，结果应与 JSON 通道一致
        image, target = click_pair()
        status, uploaded = call_multipart(
            base,
            "/api/v1/solve/upload",
            {"type": "click", "top_k": 3},
            {"image": ("image.png", _png_bytes(image)), "target": ("target.png", _png_bytes(target))},
        )
        up_point = uploaded["results"][0]["payload"]["points"][0] if uploaded.get("results") else None
        up_near = up_point is not None and abs(up_point[0] - 69) <= 3 and abs(up_point[1] - 33) <= 3
        checks.append(("文件直传", status == 200 and up_near, f"点 {up_point}，与 JSON 通道一致"))

        # "/" 返回 HTML 而不是 JSON，单独用原始请求验（不要走 call()）
        with urllib.request.urlopen(base + "/", timeout=10) as response:
            html = response.read().decode("utf-8")
            checks.append(("页面", response.status == 200 and "<div id=\"root\">" in html, "返回 SPA 入口"))

        status, datasets = call(base, "/api/v1/datasets")
        checks.append(("数据集", status == 200, f"{len(datasets.get('datasets', []))} 个集"))
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        handle.close()

    failed = [item for item in checks if not item[1]]
    for name, ok, detail in checks:
        print(f"[{'通过' if ok else '失败'}] {name}：{detail}")
    print(f"服务进程已停止（pid {process.pid}）；日志：{logs}；数据：{data_dir}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
