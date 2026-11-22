"""命令行训练：读数据集 → 训练指定方案/变体 → 落盘 → 激活。

用法
    python scripts/train.py --type arithmetic --solver template --set synth-arith
    python scripts/train.py --type arithmetic --solver template --variant median3+otsu --set synth-arith
    python scripts/train.py --type text --solver template --set synth-text --no-activate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import load_settings  # noqa: E402
from core.log import configure_logging  # noqa: E402
from core.registry import discover  # noqa: E402
from service.datasets import DatasetStore  # noqa: E402
from service.store import ModelStore  # noqa: E402
from service.training import train_all_variants, train_solver  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="训练验证码子模")
    parser.add_argument("--type", dest="type_id", required=True)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--variant", default=None, help="留空则训练该方案声明的全部变体")
    parser.add_argument("--set", dest="set_name", required=True)
    parser.add_argument("--no-activate", action="store_true", help="只落盘不激活（对照实验用）")
    parser.add_argument("--prune", type=int, default=0, help="训练后每个变体只保留最近 N 个版本，0 表示不清理")
    args = parser.parse_args(argv)

    configure_logging("INFO")
    settings = load_settings()
    registry = discover(settings.plugin_dirs)
    models = ModelStore(settings.models_dir)
    datasets = DatasetStore(settings.sets_dir)
    activate = not args.no_activate

    if args.variant:
        result = train_solver(
            registry, models, datasets, settings,
            args.type_id, args.solver, args.variant, args.set_name, activate,
        )
        report = {"mode": "single", **result}
        variants = [args.variant]
    else:
        results = train_all_variants(
            registry, models, datasets, settings, args.type_id, args.solver, args.set_name, activate,
        )
        report = {"mode": "all-variants", "results": results}
        variants = [item["variant"] for item in results]

    if args.prune > 0:
        report["pruned"] = {
            variant: models.prune(args.type_id, args.solver, variant, keep=args.prune) for variant in variants
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
