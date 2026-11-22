"""生成合成验证码数据集：给"没有真实样本时也能跑通全链路"用。

定位要说清（README 与设计文档里都写了）：
    合成样本只能验证"流水线、训练、排序、接口"是否打通，**不能代表真实站点**。
    真实验证码的字体、扭曲、干扰线千差万别，必须用自己抓的标注样本重训。
    这里把噪声类型写进样本 meta，方便按噪点分组建训练集。

用法
    python scripts/make_synthetic_dataset.py --type arithmetic --set synth-arith --count 400
    python scripts/make_synthetic_dataset.py --type text --set synth-text --count 300
"""

from __future__ import annotations

import argparse
import io
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import load_settings  # noqa: E402
from core.log import configure_logging, get_logger  # noqa: E402
from service.datasets import DatasetStore  # noqa: E402

logger = get_logger("scripts.synthetic")

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)
NOISE_KINDS = ("clean", "salt", "gauss", "lines", "blur")


def pick_font(size: int, rng: random.Random) -> ImageFont.FreeTypeFont:
    candidates = [path for path in FONT_CANDIDATES if Path(path).is_file()]
    if not candidates:
        logger.warning("系统里没有找到 TrueType 字体，退回 PIL 内置位图字体（识别率会偏低）")
        return ImageFont.load_default()  # type: ignore[return-value]
    return ImageFont.truetype(rng.choice(candidates), size=size)


def arithmetic_text(rng: random.Random) -> Tuple[str, str]:
    op = rng.choice(["+", "-", "x"])
    a = rng.randint(2, 9)
    b = rng.randint(2, 9)
    if op == "-" and b > a:
        a, b = b, a
    return f"{a}{op}{b}=?", op


def text_captcha(rng: random.Random) -> str:
    alphabet = "abcdefghjkmnpqrstuvwxyz23456789"
    return "".join(rng.choice(alphabet) for _ in range(4))


def render(text: str, rng: random.Random, size: Tuple[int, int] = (128, 44)) -> Image.Image:
    width, height = size
    font_size = rng.randint(26, 32)
    font = pick_font(font_size, rng)
    background = rng.randint(228, 250)
    image = Image.new("RGB", size, (background, background, rng.randint(220, background)))
    draw = ImageDraw.Draw(image)

    char_widths: List[int] = []
    for char in text:
        box = draw.textbbox((0, 0), char, font=font)
        char_widths.append(max(1, box[2] - box[0]))
    gap = 3
    total = sum(char_widths) + gap * (len(text) - 1)
    x = max(2, (width - total) // 2)
    ink = rng.randint(10, 70)
    for char, char_width in zip(text, char_widths):
        y = rng.randint(2, max(3, height - font_size - 4))
        color = (ink + rng.randint(0, 40), ink + rng.randint(0, 30), ink + rng.randint(0, 50))
        draw.text((x, y), char, font=font, fill=color)
        x += char_width + gap
    return image


def add_noise(image: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    array = np.asarray(image).astype(np.int16)
    height, width = array.shape[:2]
    if kind == "salt":
        for _ in range(rng.randint(40, 160)):
            y, x = rng.randrange(height), rng.randrange(width)
            array[y, x] = 0 if rng.random() < 0.5 else 255
    elif kind == "gauss":
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(6, 18), array.shape)
        array = array + noise
    elif kind == "lines":
        image = image.copy()
        draw = ImageDraw.Draw(image)
        for _ in range(rng.randint(1, 2)):
            points = [(rng.randrange(width), rng.randrange(height)) for _ in range(3)]
            draw.line(points, fill=rng.randint(80, 160), width=1)
        array = np.asarray(image).astype(np.int16)
    elif kind == "blur":
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))
        array = np.asarray(image).astype(np.int16)
    array = np.clip(array, 0, 255).astype(np.uint8)
    result = Image.fromarray(array)
    if rng.random() < 0.35:  # 轻微旋转：让模板见一点角度变化
        result = result.rotate(rng.uniform(-3.0, 3.0), fillcolor=(245, 245, 245), resample=Image.BICUBIC)
    return result


def to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="生成合成验证码数据集")
    parser.add_argument("--type", dest="type_id", default="arithmetic", choices=["arithmetic", "text"])
    parser.add_argument("--set", dest="set_name", required=True, help="数据集名，如 synth-arith")
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--clean-only", action="store_true", help="只生成无噪点样本（隔离变量用）")
    args = parser.parse_args(argv)

    configure_logging("INFO")
    settings = load_settings()
    store = DatasetStore(settings.sets_dir)
    rng = random.Random(args.seed)
    for index in range(args.count):
        noise_kind = "clean" if args.clean_only else NOISE_KINDS[index % len(NOISE_KINDS)]
        label = arithmetic_text(rng)[0] if args.type_id == "arithmetic" else text_captcha(rng)
        image = add_noise(render(label, rng), noise_kind, rng)
        store.append_sample(
            args.set_name,
            args.type_id,
            label,
            to_png_bytes(image),
            meta={"synthetic": True, "noise": noise_kind, "seed": args.seed},
        )
    logger.info("已生成 %d 条样本到数据集 %s（类型 %s）", args.count, args.set_name, args.type_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
