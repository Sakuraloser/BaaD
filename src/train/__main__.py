"""Extract missing decision features and run two-stage training."""

import argparse
from pathlib import Path

import yaml

from ..collect.snapshot import Snapshot
from ..collect.storage import read_json
from .features import extract_features
from .train import _artifact_path, _output_dir, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/collect.yaml")
    parser.add_argument("--output-dir", help="directory containing collection and run artifacts")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.output_dir:
        config["output_dir"] = args.output_dir

    train_features = _artifact_path(config, "train_features", "features/features.json")
    if not train_features.exists():
        labels = read_json(_artifact_path(config, "train_labels", "labels/labels.json"))
        validation_labels = _artifact_path(config, "validation_labels", "labels/validation_labels.json")
        if validation_labels.exists():
            labels += read_json(validation_labels)
        if not labels:
            parser.error("no resolved training or validation labels")
        snapshot_dir = _output_dir(config) / "snapshots"
        ids = dict.fromkeys(label["checkpoint_id"] for label in labels)
        snapshots = [Snapshot.load(snapshot_dir / f"{checkpoint_id}.json") for checkpoint_id in ids]
        config.setdefault("features", {})["output"] = str(train_features)
        extract_features(snapshots, config)

    print(train(config)["metrics"])


if __name__ == "__main__":
    main()
