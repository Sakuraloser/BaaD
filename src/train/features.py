"""Frozen Qwen representations shared by training and routing.

The base model is loaded once, set to eval mode with every parameter's gradient
disabled, and its last hidden layer (at the last non-padding token of the
decision prompt) is read out to CPU. The same :class:`FeatureExtractor` path is
reused for live boundary-head inference during evaluation, so training and
deployment consume the exact same ``h_phi(s, k)``.

Features are cached on disk keyed by the full feature version (base model,
chat template, layer and dtype), so a configuration change invalidates the
cache rather than silently mixing representations.
"""

from pathlib import Path

import torch

from ..collect.snapshot import decision_messages
from ..collect.storage import digest, read_json, write_json

#: Bump whenever the decision prompt construction changes.
TEMPLATE_VERSION = 1

_DTYPE_NAMES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _dtype(config):
    name = (
        (config.get("features", {}) or {}).get("inference_dtype")
        or config.get("model", {}).get("inference_dtype")
        or "bfloat16"
    )
    if name not in _DTYPE_NAMES:
        raise ValueError(f"unsupported inference dtype {name!r}")
    return _DTYPE_NAMES[name]


def _feature_path(config):
    features = config.get("features", {}) or {}
    if features.get("output"):
        return Path(features["output"])
    root = config.get("output_dir") or config.get("data", {}).get("output_dir")
    if root:
        return Path(root) / "features" / "features.json"
    return Path("features.json")


class FeatureExtractor:
    """Loads the frozen base model and encodes decision states to CPU vectors."""

    def __init__(self, config):
        model_config = config.get("model", {})
        path = model_config.get("path")
        if not path:
            raise ValueError("model.path must be configured for feature extraction")

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.dtype = _dtype(config)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=self.dtype, trust_remote_code=True
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        features = config.get("features", {}) or {}
        self.layer = int(features.get("layer", -1))
        self.max_length = int(features.get("max_length", 2048))
        self.model_key = model_config.get("revision") or model_config.get("name") or path
        self.feature_version = digest({
            "model": self.model_key,
            "template": TEMPLATE_VERSION,
            "layer": self.layer,
            "dtype": str(self.dtype),
            "thinking": bool(model_config.get("thinking", False)),
            "max_length": self.max_length,
            "chat_template": self.tokenizer.chat_template,
            "truncation": "reject",
        })

    @property
    def dim(self):
        return int(self.model.config.hidden_size)

    def encode(self, snapshot):
        """Return the last-layer, last-token hidden vector for ``snapshot``."""
        messages = decision_messages(snapshot)
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
            enable_thinking=bool(self.config.get("model", {}).get("thinking", False)),
        )
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=False, add_special_tokens=False
        )
        if inputs["input_ids"].shape[1] > self.max_length:
            raise ValueError("Decision context exceeds features.max_length; increase it explicitly")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[self.layer]  # [1, T, H]
        lengths = inputs["attention_mask"].sum(dim=1) - 1
        index = lengths[0].clamp(min=0)
        return hidden[0, index, :].float().cpu().numpy()

    def encode_batch(self, snapshots):
        return {snapshot.checkpoint_id: self.encode(snapshot) for snapshot in snapshots}


def _load_cache(config):
    path = _feature_path(config)
    if path.exists():
        return read_json(path)
    return {"feature_version": None, "rows": []}


def _save_cache(config, payload):
    write_json(_feature_path(config), payload)


def extract_features(snapshots, config):
    """Encode a list of snapshots, reusing the on-disk cache where possible.

    Returns the feature table ``{"feature_version", "dim", "model", "dtype",
    "layer", "rows"}`` where every row carries ``checkpoint_id``, ``question_id``,
    ``split``, ``dimension`` and the CPU ``feature`` vector.
    """
    extractor = FeatureExtractor(config)
    cache = _load_cache(config)

    rows = []
    known = set()
    if cache.get("feature_version") == extractor.feature_version:
        rows.extend(cache.get("rows", []))
        known = {row["checkpoint_id"] for row in rows}

    for snapshot in snapshots:
        if snapshot.checkpoint_id in known:
            continue
        feature = extractor.encode(snapshot)
        rows.append({
            "checkpoint_id": snapshot.checkpoint_id,
            "question_id": snapshot.question_id,
            "split": snapshot.split,
            "dimension": snapshot.dimension,
            "feature": feature.tolist(),
        })
        known.add(snapshot.checkpoint_id)

    payload = {
        "feature_version": extractor.feature_version,
        "dim": extractor.dim,
        "model": extractor.model_key,
        "dtype": str(extractor.dtype),
        "layer": extractor.layer,
        "rows": rows,
    }
    _save_cache(config, payload)
    return payload
