"""Evaluate the selected boundary head and baselines on held-out questions."""

import argparse
from pathlib import Path

import torch
import yaml

from ..collect.collect import make_judge
from ..collect.storage import read_json
from ..train.boundary import BoundaryHead
from ..train.checkpoint import metadata_from_config
from ..train.features import FeatureExtractor
from .eval import _default_policies, evaluate_live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/collect.yaml")
    parser.add_argument("--head", type=Path)
    parser.add_argument("--output-dir", help="directory containing collection and run artifacts")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.output_dir:
        config["output_dir"] = args.output_dir
    root = Path(config.get("output_dir") or config.get("data", {}).get("output_dir") or "data")
    visible = read_json(root / "agent_visible.json")
    questions = [entry for entry in visible.values() if entry.get("split") == "test"]
    if not questions:
        parser.error("no test questions in agent_visible.json")

    checkpoint = torch.load(args.head or root / "runs" / "selected_head.pt",
                            map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    expected = metadata_from_config(config)
    for key in ("dimensions", "base_model", "threshold"):
        if metadata[key] != expected[key]:
            parser.error(f"selected head and evaluation config differ in {key}")

    extractor = FeatureExtractor(config)
    if metadata["feature_version"] != extractor.feature_version:
        parser.error("selected head and extractor feature versions differ")
    head = BoundaryHead(checkpoint["hidden_size"])
    head.load_state_dict(checkpoint["state"])
    head.eval()
    config.setdefault("training", {})["enabled_dimensions"] = checkpoint["trained_dimensions"]
    judge = make_judge(config, root)
    report = evaluate_live(questions, _default_policies(head, extractor, config), judge, config)
    print(report["aggregates"])


if __name__ == "__main__":
    main()
