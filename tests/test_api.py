"""接口级测试：目录、识别、鉴权、批量任务、路径安全。"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from main import create_app

from .helpers import block_puzzle_pair, click_pair, noise_canvas


def _data_uri(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.fixture()
def client(settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_catalog_lists_types_and_plugin(client):
    response = client.get("/api/v1/catalog")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    ids = {item["id"] for item in payload["types"]}
    assert {"arithmetic", "click", "slider", "text", "demo"} <= ids
    assert any(source.startswith("plugin:") for source in payload["sources"])


def test_health_and_route_table(client):
    health = client.get("/api/v1/health").json()
    assert health["ok"] and health["auth_required"] is False
    routes = client.get("/api/v1/route-table").json()["routes"]
    assert any("/api/v1/solve" in route for route in routes)


def test_solve_click_returns_sorted_results(client):
    image, target = click_pair((50, 20))
    response = client.post(
        "/api/v1/solve",
        json={"type": "click", "images": {"image": _data_uri(image), "target": _data_uri(target)}, "top_k": 2},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["results"]
    scores = [item["score"] for item in payload["results"]]
    assert scores == sorted(scores, reverse=True)
    assert payload["results"][0]["payload"]["points"]


def test_solve_slider_block_via_api(client):
    image, piece = block_puzzle_pair(hole_x=188)
    response = client.post(
        "/api/v1/solve",
        json={
            "type": "slider",
            "images": {"image": _data_uri(image), "piece": _data_uri(piece)},
            "solvers": ["block"],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["results"], payload["diagnostics"]
    assert payload["results"][0]["payload"]["x"] == 188
    assert payload["diagnostics"]["images"]["piece"] == [47, 155]


def test_solve_unknown_type_is_400(client):
    response = client.post(
        "/api/v1/solve",
        json={"type": "nope", "images": {"image": _data_uri(noise_canvas(40, 20))}},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "no_solver"


def test_validation_error_shape(client):
    response = client.post("/api/v1/solve", json={"type": "click"})
    assert response.status_code == 400
    body = response.json()
    assert body["ok"] is False and body["code"] == "invalid_request"


def test_path_outside_roots_is_denied(client):
    response = client.post(
        "/api/v1/solve",
        json={"type": "click", "images": {"image": {"path": "/etc/passwd"}, "target": {"path": "/etc/hosts"}}},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "path_denied"


def test_batch_runs_as_task(client):
    image, target = click_pair((40, 18))
    item = {"type": "click", "images": {"image": _data_uri(image), "target": _data_uri(target)}}
    response = client.post("/api/v1/solve/batch", json={"items": [item, item]})
    task_id = response.json()["task"]["id"]
    deadline = time.time() + 15
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/v1/tasks/{task_id}").json()["task"]
        if status["status"] in {"succeeded", "failed"}:
            break
        time.sleep(0.05)
    assert status is not None and status["status"] == "succeeded", status
    assert status["result"]["count"] == 2


def test_feedback_is_persisted(client, settings):
    response = client.post(
        "/api/v1/feedback",
        json={"type": "click", "chosen": {"points": [[1, 2]]}, "solvers": ["click.ncc@gray"]},
    )
    assert response.status_code == 200
    assert settings.feedback_file.is_file()
    assert "click.ncc@gray" in settings.feedback_file.read_text(encoding="utf-8")


def test_token_required_when_configured(settings, tmp_path: Path):
    settings.api_token = "secret-token"
    app = create_app(settings)
    with TestClient(app) as guarded:
        assert guarded.get("/api/v1/catalog").status_code == 401
        ok = guarded.get("/api/v1/catalog", headers={"X-API-Token": "secret-token"})
        assert ok.status_code == 200
        bearer = guarded.get("/api/v1/catalog", headers={"Authorization": "Bearer secret-token"})
        assert bearer.status_code == 200


def _png_file(array: np.ndarray):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_solve_upload_multipart_files(client):
    image, target = click_pair((50, 20))
    response = client.post(
        "/api/v1/solve/upload",
        data={"type": "click", "top_k": 2},
        files={
            "image": ("image.png", _png_file(image), "image/png"),
            "target": ("target.png", _png_file(target), "image/png"),
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["results"]
    assert payload["results"][0]["payload"]["points"]


def test_solve_upload_missing_required_field_is_400(client):
    image, _ = click_pair((50, 20))
    response = client.post(
        "/api/v1/solve/upload",
        data={"type": "click"},
        files={"image": ("image.png", _png_file(image), "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "bad_images"


def test_solve_upload_unknown_type_is_400(client):
    image, _ = click_pair((50, 20))
    response = client.post(
        "/api/v1/solve/upload",
        data={"type": "nope"},
        files={"image": ("image.png", _png_file(image), "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "no_solver"


def test_solve_upload_extra_field_is_400(client):
    image, target = click_pair((50, 20))
    response = client.post(
        "/api/v1/solve/upload",
        data={"type": "click"},
        files={
            "image": ("image.png", _png_file(image), "image/png"),
            "target": ("target.png", _png_file(target), "image/png"),
            "bogus": ("x.png", _png_file(image), "image/png"),
        },
    )
    assert response.status_code == 400
    assert response.json()["code"] == "bad_images"
