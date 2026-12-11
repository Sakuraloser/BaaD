"""Rebuild labels from saved pairs, counting unjudged attempts as incorrect."""

import argparse
from pathlib import Path

from .collect import _export_labels
from .labels import summarize_pair
from .storage import read_json


def rebuild(root):
    ids = []
    results = []
    for path in sorted((root / "pairs").glob("*.json")):
        record = read_json(path)
        paths, label = summarize_pair(record, null_as_wrong=True)
        ids.append(record["question_id"])
        results.append((record["checkpoint_id"], label, sum(p["count"] for p in paths)))
    if not ids:
        raise ValueError(f"No pair records in {root / 'pairs'}")
    return _export_labels(root, ids, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Collection directory containing pairs/")
    coverage = rebuild(parser.parse_args().root)
    print(f"Resolved {coverage['resolved']}, pending {coverage['pending']}")
