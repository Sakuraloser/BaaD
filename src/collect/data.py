"""Dataset preparation and reference isolation.

This module turns the configured HotpotQA shards into three artifacts that
together enforce the isolation invariant used everywhere else in the project:

* ``split_manifest.json``      -- the immutable question-ID split
  (train/validation/test), the seed, the dataset version and a content digest.
  Nothing may be created from a question before this manifest exists, and it
  must never be silently overwritten by a different split.
* ``agent_visible.json``       -- what the model / boundary head are allowed to
  see: the question text and the permitted context (HotpotQA ``context``
  paragraphs) plus non-answer metadata (``type`` / ``level``).
* ``private_references.json``  -- gold answers and optional supporting facts,
  consumed *only* by :class:`judge.Judge` so a candidate answer can be scored.

The two reference files are deliberately separate so that a feature extractor,
collector or router can read every input it is entitled to without ever being
able to read the answer it is trying to predict.
"""

import glob
import json
import os
import random
import re
from pathlib import Path

from .storage import digest, read_json, write_json

MANIFEST_VERSION = 1

#: Fields every HotpotQA record must carry after normalization.
REQUIRED_FIELDS = ("id", "question", "answer")

#: Optional fields that may be exported to the *agent-visible* side.
_OPTIONAL_INPUT_FIELDS = ("type", "level", "context")

#: Optional fields that stay on the *private reference* side.
_OPTIONAL_REFERENCE_FIELDS = ("supporting_facts", "yes_no_answer")


def _iter_source_files(path):
    """Return the shard files under ``path`` (a file or a directory)."""
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        files = []
        for pattern in ("**/*.parquet", "**/*.jsonl", "**/*.json"):
            files.extend(glob.glob(os.path.join(path, pattern), recursive=True))
        # De-duplicate while preserving a stable order.
        return [Path(f) for f in sorted(set(files))]
    raise FileNotFoundError(f"dataset path not found: {path}")


def _load_parquet(source):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment specific
        raise ImportError(
            f"pyarrow is required to read {source}; install it or provide jsonl shards"
        ) from exc
    table = pq.read_table(source)
    return [dict(row) for row in table.to_pylist()]


def _load_json_lines(source):
    text = Path(source).read_text(encoding="utf-8").strip()
    if not text:
        return []
    # Accept either a JSON array or one JSON object per line.
    try:
        value = json.loads(text)
        if isinstance(value, list):
            return [dict(item) for item in value]
        return [dict(value)]
    except json.JSONDecodeError:
        records = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                records.append(dict(json.loads(line)))
        return records


def _load_records(path):
    """Load and return the raw records from every shard under ``path``."""
    records = []
    sources = _iter_source_files(path)
    if not sources:
        raise FileNotFoundError(f"no dataset shards found under {path}")
    for source in sources:
        suffix = source.suffix.lower()
        if suffix == ".parquet":
            records.extend(_load_parquet(source))
        elif suffix in (".jsonl", ".json"):
            records.extend(_load_json_lines(source))
        else:
            raise ValueError(f"unsupported dataset shard format: {source}")
    return records


def _math_answer(solution):
    """Keep full private reference when several boxes need interpretation."""
    boxes = list(re.finditer(r"\\boxed\s*", solution))
    if len(boxes) != 1:
        return solution
    tail = solution[boxes[0].end():]
    if not tail.startswith("{"):
        return tail.split("$", 1)[0].strip() or solution
    depth = 0
    for index, char in enumerate(tail):
        if index and tail[index - 1] == "\\":
            continue
        depth += (char == "{") - (char == "}")
        if depth == 0:
            return tail[1:index].strip() or solution
    return solution


def _normalize(record):
    """Validate required fields and return a stable, hashable record."""
    record = dict(record)
    if "prompt" in record and "reward_model" in record:
        messages = record["prompt"]
        if (not isinstance(messages, list) or len(messages) != 1
                or not isinstance(messages[0], dict) or messages[0].get("role") != "user"):
            raise ValueError("DAPO prompt must contain one user message")
        question = messages[0].get("content")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("DAPO prompt must contain nonempty text")
        reward = record["reward_model"]
        answer = reward.get("ground_truth") if isinstance(reward, dict) else None
        if type(answer) not in (str, int) or not str(answer).strip():
            raise ValueError("DAPO record requires reward_model.ground_truth")
        return {"id": "dapo-" + digest(question), "question": question, "answer": str(answer).strip()}
    if "problem" in record and "solution" in record:
        question = record["problem"].strip()
        solution = record.pop("solution").strip()
        if not solution:
            raise ValueError("MATH reference is empty")
        record.update(id="math-" + digest(question), question=question, answer=_math_answer(solution))
    for field in REQUIRED_FIELDS:
        if field not in record:
            raise ValueError(f"dataset record missing required field {field!r}: {record}")
    question_id = str(record["id"]).strip()
    question = str(record["question"]).strip()
    answer = str(record["answer"]).strip()
    if not question_id:
        raise ValueError("dataset record has an empty id")
    if not question:
        raise ValueError(f"dataset record {question_id!r} has an empty question")
    normalized = {"id": question_id, "question": question, "answer": answer}
    for field in _OPTIONAL_INPUT_FIELDS:
        if field in record and record[field] is not None:
            normalized[field] = record[field]
    for field in _OPTIONAL_REFERENCE_FIELDS:
        if field in record and record[field] is not None:
            normalized[field] = record[field]
    return normalized


def _deduplicate(records):
    """Collapse duplicate question IDs; reject conflicting duplicates."""
    by_id = {}
    for record in records:
        question_id = record["id"]
        previous = by_id.get(question_id)
        if previous is not None:
            if digest(previous) != digest(record):
                raise ValueError(f"conflicting duplicate records for question {question_id!r}")
            continue
        by_id[question_id] = record
    return by_id


def _split_question_ids(question_ids, ratios, seed):
    """Split question IDs into contiguous, complete groups using ``ratios``.

    The IDs are deterministically shuffled with ``seed`` before the cut points
    are derived, so re-running with the same seed reproduces the same split.
    """
    if not ratios:
        raise ValueError("data.split_ratios must be configured before any split is created")
    rng = random.Random(seed)
    ids = sorted(question_ids)
    rng.shuffle(ids)
    names = list(ratios)
    weights = [float(ratios[name]) for name in names]
    if any(weight < 0 for weight in weights):
        raise ValueError("split ratios must be non-negative")
    total = sum(weights)
    if total <= 0:
        raise ValueError("split ratios must have a positive total")

    boundaries = []
    accumulated = 0.0
    for weight in weights:
        accumulated += weight
        boundaries.append(int(len(ids) * accumulated / total))
    boundaries[-1] = len(ids)

    splits = {}
    start = 0
    for name, end in zip(names, boundaries):
        splits[name] = ids[start:end]
        start = end
    return splits


def _split_of(question_id, splits):
    for name, ids in splits.items():
        if question_id in ids:
            return name
    raise ValueError(f"question {question_id!r} not present in the split manifest")


def _manifest_signature(manifest):
    """The subset of a manifest that defines the split identity."""
    return (
        manifest.get("manifest_version"),
        manifest.get("seed"),
        tuple(sorted((manifest.get("ratios") or {}).items())),
        manifest.get("content_digest"),
        manifest.get("dataset_version"),
    )


def prepare_dataset(config):
    """Prepare the split manifest and the isolated agent/private references.

    Reads ``config["data"]``:

    * ``path``          -- HotpotQA shard directory (parquet / jsonl / json).
    * ``split_seed``    -- deterministic split seed (default 0).
    * ``split_ratios``  -- ``{"train": .., "validation": .., "test": ..}``.
    * ``output_dir``    -- destination directory (falls back to ``config["output_dir"]``
      or ``"data"``).
    * ``dataset_version`` -- optional explicit version; defaults to the content digest.

    Returns the split manifest dict and refuses to overwrite an existing
    manifest that describes a different split.
    """
    data_config = config.get("data", {})
    path = data_config.get("path")
    if not path:
        raise ValueError("data.path must be configured before preparing the dataset")
    seed = data_config.get("split_seed", 0)
    ratios = data_config.get("split_ratios")
    output_dir = Path(data_config.get("output_dir") or config.get("output_dir") or "data")
    output_dir.mkdir(parents=True, exist_ok=True)

    normalized = [_normalize(record) for record in _load_records(path)]
    by_id = _deduplicate(normalized)
    ordered = [by_id[question_id] for question_id in sorted(by_id)]
    if not ordered:
        raise ValueError(f"dataset at {path!r} contains no usable records")
    content_digest = digest(ordered)
    dataset_version = data_config.get("dataset_version") or content_digest[:16]

    splits = _split_question_ids(sorted(by_id), ratios, seed)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "dataset_version": dataset_version,
        "seed": seed,
        "ratios": dict(ratios),
        "content_digest": content_digest,
        "record_count": len(ordered),
        "splits": splits,
        "dataset_path": str(path),
    }

    manifest_path = output_dir / "split_manifest.json"
    if manifest_path.exists():
        existing = read_json(manifest_path)
        if _manifest_signature(existing) != _manifest_signature(manifest):
            raise ValueError(
                "refusing to overwrite an existing split manifest with a different one"
            )
        if (output_dir / "agent_visible.json").exists() and (output_dir / "private_references.json").exists():
            return existing

    visible = {}
    private = {}
    for record in ordered:
        question_id = record["id"]
        entry = {
            "id": question_id,
            "question": record["question"],
            "split": _split_of(question_id, splits),
        }
        for field in _OPTIONAL_INPUT_FIELDS:
            if field in record:
                entry[field] = record[field]
        visible[question_id] = entry

        reference = {"answer": record["answer"]}
        for field in _OPTIONAL_REFERENCE_FIELDS:
            if field in record:
                reference[field] = record[field]
        private[question_id] = reference

    write_json(manifest_path, manifest)
    write_json(output_dir / "agent_visible.json", visible)
    write_json(output_dir / "private_references.json", private)
    return manifest
