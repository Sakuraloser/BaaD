#!/usr/bin/env python3
"""Build decision trees using a YAML configuration and optional path overrides."""

import argparse
import sys
from pathlib import Path

import yaml

#: Repo root (the parent of scripts/), used to resolve configs/ and src/.
ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="BaaS decision-tree collection")
    parser.add_argument("--config", default="configs/collect.yaml")
    parser.add_argument("--data-path", default=None, help="override data.path")
    parser.add_argument("--output-dir", default=None, help="override output_dir")
    parser.add_argument("--repetitions", type=int, choices=[1], default=None,
                        help="override collection.repetitions")
    parser.add_argument("--relabel", choices=("weighted", "internal"),
                        help="export node labels offline from the last completed collection")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if args.data_path:
        config.setdefault("data", {})["path"] = args.data_path
    if args.output_dir:
        config["output_dir"] = args.output_dir
        config.setdefault("data", {})["output_dir"] = args.output_dir
    if args.repetitions is not None:
        config.setdefault("collection", {})["repetitions"] = args.repetitions

    sys.path.insert(0, str(ROOT))
    from src.collect import collect, relabel

    coverage = relabel(config, args.relabel) if args.relabel else collect(config)
    print("collection coverage:", coverage)


if __name__ == "__main__":
    main()
