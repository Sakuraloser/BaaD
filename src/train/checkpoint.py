"""Atomic training-state persistence and validated restoration.

Training state is written through a temporary file in the destination
directory, flushed to disk and atomically renamed, so an interrupted run never
observes a half-written checkpoint. Restoration validates the on-disk schema and
compares the checkpoint's metadata (dimension order, base model, feature/label
versions and reward settings) against the caller's expectation before any state
is loaded back into a live model.
"""

import os
import random
import tempfile

import torch

from ..collect.snapshot import DIMENSIONS

STATE_SCHEMA_VERSION = 1

#: Keys every training-state payload must contain.
REQUIRED_KEYS = (
    "head_state",
    "optimizer_state",
    "scheduler_state",
    "phase",
    "epoch",
    "global_step",
    "batch_order",
    "cursor",
    "rng_states",
    "best_score",
    "metadata",
)

#: Metadata keys compared against the caller's expectation before a resume.
METADATA_KEYS = (
    "dataset_digest",
    "dimensions",
    "base_model",
    "feature_version",
    "label_version",
    "reward_config",
    "threshold",
    "phase",
)


def capture_rng_states():
    """Snapshot the states of every RNG source used during training."""
    import numpy as np  # local import: numpy is only needed for its RNG state

    return {
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def restore_rng_states(states):
    """Restore the RNG states captured by :func:`capture_rng_states`."""
    import numpy as np

    torch.set_rng_state(states["torch"])
    if states.get("torch_cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["torch_cuda"])
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])


def metadata_from_config(config, feature_version=None, label_version=None, phase=None):
    """Build the metadata block a training state is expected to carry.

    Keeping this derivation in one place means a resume is only accepted when
    the checkpoint was produced by a compatible configuration.
    """
    reward = config.get("reward", {})
    training = config.get("training", {})
    model = config.get("model", {})
    return {
        "dimensions": tuple(DIMENSIONS),
        "base_model": model.get("revision") or model.get("name") or model.get("path", ""),
        "feature_version": feature_version,
        "label_version": label_version,
        "reward_config": {
            "cost_weight": reward.get("cost_weight"),
            "reference_tokens": reward.get("reference_tokens", 1000),
            "label_temperature": reward.get("label_temperature", 0.1),
            "entropy_weight": training.get("entropy_weight", 0.0),
        },
        "threshold": config.get("deployment", {}).get("threshold", 0.5),
        "phase": phase,
    }


def save_training_state(path, training_state):
    """Atomically persist a complete training state.

    ``training_state`` must contain the head / optimizer / scheduler state
    dicts, the phase, epoch, global step, the reproducible batch order, the
    sampler cursor, RNG states, the best validation score and a metadata block
    (see :func:`metadata_from_config`).
    """
    missing = [key for key in REQUIRED_KEYS if key not in training_state]
    if missing:
        raise ValueError(f"training state missing required keys: {missing}")
    payload = {"schema_version": STATE_SCHEMA_VERSION}
    payload.update(training_state)
    _atomic_save(path, payload)


def restore_training_state(path, expected_metadata):
    """Load a trusted local checkpoint, validate it, and return its state dict.

    ``expected_metadata`` may be the return value of :func:`metadata_from_config`
    (``None`` values are ignored so a partially-known configuration still
    resumes). The returned dict is exactly what :func:`save_training_state`
    wrote, with the caller responsible for loading the tensors back into a
    freshly constructed head / optimizer / scheduler.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no training state at {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != STATE_SCHEMA_VERSION:
        raise ValueError("training state has an incompatible schema")
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"training state missing required keys: {missing}")
    _validate_metadata(payload.get("metadata", {}), expected_metadata or {})
    return payload


def _atomic_save(path, payload):
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=directory, suffix=".pt.tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _validate_metadata(actual, expected):
    for key in METADATA_KEYS:
        want = expected.get(key)
        if want is None:
            continue
        have = actual.get(key)
        if have != want:
            raise ValueError(
                f"resume rejected: {key} mismatch (checkpoint {have!r} != expected {want!r})"
            )
    actual_dims = tuple(actual.get("dimensions", ()))
    if actual_dims and actual_dims != tuple(DIMENSIONS):
        raise ValueError(
            f"resume rejected: dimension order {actual_dims!r} != {tuple(DIMENSIONS)!r}"
        )
