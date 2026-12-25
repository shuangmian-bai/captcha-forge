"""方案级测试：点选、滑块、插件，以及"训练→识别"的算术闭环。"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from core import expr
from scripts import make_synthetic_dataset as synth
from service.training import train_solver
from solvers.base import SolveOptions, SolveRequest

from .helpers import block_puzzle_pair, checker, click_pair, slider_pair


def _solve(dispatcher, type_id, images, **kwargs):
    options = SolveOptions(**kwargs)
    return dispatcher.solve(SolveRequest(type_id=type_id, images=images, options=options))


def test_click_ncc_returns_target_center(dispatcher):
    image, target = click_pair((60, 24))
    report = _solve(dispatcher, "click", {"image": image, "target": target})
    assert report["results"], report["diagnostics"]
    point = report["results"][0]["payload"]["points"][0]
    assert abs(point[0] - (60 + target.shape[1] / 2)) <= 2.0
    assert abs(point[1] - (24 + target.shape[0] / 2)) <= 2.0


def test_click_expect_returns_multiple_points(dispatcher):
    image, target = click_pair((30, 18))
    second = checker(18, seed=9)
    image[10:28, 100:118] = second
    report = _solve(dispatcher, "click", {"image": image, "target": target}, expect=2)
    payload = report["results"][0]["payload"]
    assert len(payload["points"]) == 2


def test_slider_profile_finds_gap(dispatcher):
    slider, background = slider_pair(hole_x=72)
    report = _solve(dispatcher, "slider", {"image": slider, "background": background})
    results = report["results"]
    assert results
    assert abs(results[0]["payload"]["x"] - 72) <= 4


def test_slider_edge_runs_with_single_image(dispatcher):
    slider, _ = slider_pair(hole_x=80)
    report = _solve(dispatcher, "slider", {"image": slider}, solvers=["edge"])
    assert report["results"]
    assert 60 <= report["results"][0]["payload"]["x"] <= 110


def test_slider_block_white_variant_finds_hole(dispatcher):
    image, piece = block_puzzle_pair(hole_x=176)
    report = _solve(
        dispatcher,
        "slider",
        {"image": image, "piece": piece},
        solvers=["block"],
        variants=["white"],
    )
    results = report["results"]
    assert results, report["diagnostics"]
    assert results[0]["payload"]["x"] == 176
    assert results[0]["methods"][0]["detail"]["white_frac"] == 1.0


def test_slider_block_dark_variant_contrast_fallback(dispatcher):
    image, piece = block_puzzle_pair(hole_x=203)
    report = _solve(
        dispatcher,
        "slider",
        {"image": image, "piece": piece},
        solvers=["block"],
        variants=["dark"],
    )
    results = report["results"]
    assert results, report["diagnostics"]
    assert abs(results[0]["payload"]["x"] - 203) <= 1
    assert results[0]["methods"][0]["detail"]["fallback"] is True


def test_slider_block_missing_piece_is_skipped(dispatcher):
    image, _ = block_puzzle_pair(hole_x=176)
    report = _solve(dispatcher, "slider", {"image": image}, solvers=["block"])
    assert report["results"] == []
    reasons = " ".join(item["reason"] for item in report["diagnostics"]["skipped"])
    assert "piece" in reasons


def test_slider_block_without_alpha_returns_no_candidate(dispatcher):
    image, piece = block_puzzle_pair(hole_x=176)
    opaque_piece = piece[..., :3].copy()
    report = _solve(dispatcher, "slider", {"image": image, "piece": opaque_piece}, solvers=["block"])
    assert report["results"] == []
    assert report["diagnostics"]["candidates"] == 0


def test_plugin_type_is_discovered(dispatcher):
    image = np.full((30, 90, 3), 240, dtype=np.uint8)
    image[10:20, 20:40] = 20
    report = _solve(dispatcher, "demo", {"image": image})
    payload = report["results"][0]["payload"]
    assert payload["width"] == 90 and payload["height"] == 30
    assert 0 < payload["ink_ratio"] < 1


def test_missing_input_is_skipped_with_reason(dispatcher):
    image, _ = click_pair()
    report = _solve(dispatcher, "click", {"image": image})
    assert report["results"] == []
    reasons = " ".join(item["reason"] for item in report["diagnostics"]["skipped"])
    assert "target" in reasons


@pytest.fixture(scope="module")
def arithmetic_app(tmp_path_factory):
    """模块级夹具：生成小样本集、训练一份子模，供多条用例复用。"""
    from core.config import Settings
    from core.registry import discover
    from service.datasets import DatasetStore
    from service.dispatcher import Dispatcher
    from service.store import ModelStore

    root = tmp_path_factory.mktemp("arith")
    settings = Settings.from_env(
        {
            "CAPTCHA_DATA_DIR": str(root / "data"),
            "CAPTCHA_VIEW_DIR": str(root / "view"),
            "CAPTCHA_PLUGIN_DIRS": str(Path(__file__).resolve().parent.parent / "plugins"),
        }
    )
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.sets_dir.mkdir(parents=True, exist_ok=True)
    registry = discover(settings.plugin_dirs)
    models = ModelStore(settings.models_dir)
    datasets = DatasetStore(settings.sets_dir)
    rng = random.Random(99)
    for index in range(160):
        text, _ = synth.arithmetic_text(rng)
        image = synth.add_noise(synth.render(text, rng), synth.NOISE_KINDS[index % 3], rng)
        datasets.append_sample("tiny", "arithmetic", text, synth.to_png_bytes(image))
    train_solver(registry, models, datasets, settings, "arithmetic", "template", "median3+otsu", "tiny", True)
    dispatcher = Dispatcher(registry, models, settings)
    yield dispatcher, rng
    dispatcher.close()


def test_arithmetic_trained_model_solves(arithmetic_app):
    dispatcher, _ = arithmetic_app
    rng = random.Random(2026)
    correct = 0
    total = 8
    for index in range(total):
        text, _ = synth.arithmetic_text(rng)
        image = synth.add_noise(synth.render(text, rng), synth.NOISE_KINDS[index % 3], rng)
        report = _solve(dispatcher, "arithmetic", {"image": np.asarray(image.convert("RGB"))}, top_k=3)
        if report["results"] and report["results"][0]["payload"]["answer"] == expr.evaluate(text):
            correct += 1
    assert correct >= total - 2, f"准确率过低：{correct}/{total}"


def test_arithmetic_reports_missing_model(registry, models, settings):
    from service.dispatcher import Dispatcher

    dispatcher = Dispatcher(registry, models, settings)
    try:
        image = np.full((40, 120, 3), 240, dtype=np.uint8)
        report = _solve(dispatcher, "arithmetic", {"image": image})
        assert report["results"] == []
        assert all("子模" in item["reason"] for item in report["diagnostics"]["skipped"])
    finally:
        dispatcher.close()
