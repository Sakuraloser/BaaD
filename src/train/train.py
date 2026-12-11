"""Supervised initialization and reward fine-tuning of the boundary head.

The head is a single linear layer over frozen Qwen features, so training only
updates ``W`` and ``a`` while the base model never receives a gradient. Stage
one fits the soft-label targets with ``BCEWithLogits`` and keeps the head with
the lowest validation cross entropy; stage two reloads that head and fine-tunes
it with the paired-reward loss. Both stages write atomic, resumable checkpoints
and the stage-two head is selected by measured deployment utility while the
stage-one candidate is retained as a fallback.
"""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as functional

from . import boundary
from . import checkpoint as checkpoint_module
from ..eval import eval as eval_module
from . import features as features_module
from ..collect.collect import make_judge
from ..collect.snapshot import DIMENSIONS
from ..collect.storage import digest, read_json, write_json


def _output_dir(config):
    return Path(config.get("output_dir") or config.get("data", {}).get("output_dir") or "data")


def _artifact_path(config, key, default):
    path = (config.get("training", {}) or {}).get(key)
    if path:
        return Path(path)
    return _output_dir(config) / default


def _load_artifact(config, key, default, required=True):
    path = _artifact_path(config, key, default)
    if not path.exists():
        if required:
            raise FileNotFoundError(f"required artifact missing: {path}")
        return None
    return read_json(path)


def _enabled_dimensions(config):
    collection = config.get("collection", {}) or {}
    training = config.get("training", {}) or {}
    return set(training.get("enabled_dimensions")
               or collection.get("enabled_dimensions")
               or list(DIMENSIONS))


def _verify_versions(config, train_features, val_features, labels):
    training = config.get("training", {}) or {}
    reward = config.get("reward", {}) or {}
    model = config.get("model", {}) or {}

    if val_features is not None and val_features.get("feature_version") != train_features.get("feature_version"):
        raise ValueError("train/validation feature versions differ")
    feature_version = train_features.get("feature_version")
    if training.get("feature_version") and feature_version != training["feature_version"]:
        raise ValueError(f"feature version mismatch: {feature_version} != {training['feature_version']}")

    base_model = model.get("revision") or model.get("name") or model.get("path", "")
    if train_features.get("model") and base_model and train_features["model"] != base_model:
        raise ValueError(f"base model mismatch: {train_features['model']} != {base_model}")

    expected_reward = {
        "cost_weight": reward.get("cost_weight"),
        "reference_tokens": reward.get("reference_tokens", 1000),
        "temperature": reward.get("label_temperature", 0.1),
    }
    for label in labels:
        if label.get("reward_config") != expected_reward:
            raise ValueError(f"label reward_config mismatch for {label['checkpoint_id']}")
    return feature_version


def _assert_split_isolation(train_question_ids, val_question_ids):
    overlap = set(train_question_ids) & set(val_question_ids)
    if overlap:
        raise ValueError(f"question IDs overlap across data splits: {sorted(overlap)[:10]}")


def _build_dataset(features, labels, enabled, expected_split=None):
    rows = {row["checkpoint_id"]: row for row in features.get("rows", [])}
    dimension_index = {name: index for index, name in enumerate(DIMENSIONS)}
    xs, dims, targets, internal, external = [], [], [], [], []
    question_ids, splits, checkpoint_ids = [], [], []

    for label in labels:
        row = rows.get(label["checkpoint_id"])
        if row is None or row["dimension"] not in enabled:
            continue
        if expected_split is not None and row["split"] != expected_split:
            continue
        if label.get("split", row["split"]) != row["split"]:
            raise ValueError("Label and feature splits differ")
        if row["dimension"] not in dimension_index:
            continue
        branches = label["branches"]
        if "I" not in branches or "E" not in branches:
            continue
        xs.append(row["feature"])
        dims.append(dimension_index[row["dimension"]])
        targets.append(float(label["target"]))
        internal.append(float(branches["I"]["reward"]))
        external.append(float(branches["E"]["reward"]))
        question_ids.append(row["question_id"])
        splits.append(row["split"])
        checkpoint_ids.append(label["checkpoint_id"])

    count = len(xs)
    return {
        "x": torch.tensor(xs, dtype=torch.float32) if count else torch.zeros((0, features.get("dim", 0))),
        "dims": torch.tensor(dims, dtype=torch.long) if count else torch.zeros((0,), dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.float32) if count else torch.zeros((0,)),
        "internal": torch.tensor(internal, dtype=torch.float32) if count else torch.zeros((0,)),
        "external": torch.tensor(external, dtype=torch.float32) if count else torch.zeros((0,)),
        "question_ids": question_ids,
        "splits": splits,
        "checkpoint_ids": checkpoint_ids,
        "count": count,
    }


def _batches(dataset, batch_size, seed):
    order = list(range(dataset["count"]))
    random.Random(seed).shuffle(order)
    batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    return batches


def _soft_cross_entropy(head, dataset):
    if dataset["count"] == 0:
        return float("inf")
    head.eval()
    with torch.no_grad():
        logits = head(dataset["x"], dataset["dims"])
        loss = functional.binary_cross_entropy_with_logits(logits, dataset["targets"])
    head.train()
    return loss.item()


def _save_best(path, head, score):
    write_json(path.with_suffix(".score.json"), {"score": score})
    checkpoint_module._atomic_save(path, {"score": score, "state": head.state_dict()})


def _reload_best_stage_one(head, config):
    """Reload the retained stage-one head before reward fine-tuning."""
    path = _best_path(config, 1)
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])


def _make_scheduler(optimizer, config, phase):
    schedule = (config.get("training", {}) or {}).get("scheduler")
    if schedule == "step":
        step = int((config.get("training", {}) or {}).get("scheduler_step", 10))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step, gamma=0.5)
    return None


def _optimizer(head, config, phase):
    training = config.get("training", {}) or {}
    lr = float(training.get(f"{phase}_learning_rate", 0.001 if phase == "supervised" else 0.0001))
    weight_decay = float(training.get("weight_decay", 0.01))
    return torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)


def _state_path(config):
    return _output_dir(config) / "runs" / "training_state.pt"


def _best_path(config, stage):
    return _output_dir(config) / "runs" / f"best_stage{stage}.pt"


def _record_history(config, event):
    path = _output_dir(config) / "runs" / "history.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


def _prepare_history(config, resume_state):
    path = _output_dir(config) / "runs" / "history.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Drop any event written after the last successful checkpoint.
    size = (resume_state or {}).get("history_bytes", 0)
    if size:
        source = Path(config["training"]["resume_from"]).with_name("history.jsonl")
        if source.exists() and source.stat().st_size >= size:
            if source.resolve() == path.resolve():
                with path.open("r+b") as stream:
                    stream.truncate(size)
            else:
                with source.open("rb") as stream:
                    path.write_bytes(stream.read(size))
            return
    path.write_bytes(b"")


def _save_state(config, head, optimizer, scheduler, phase, epoch, global_step, batches,
                cursor, best_score, metadata, best_epoch=-1, phase_complete=False):
    checkpoint_module.save_training_state(_state_path(config), {
        "history_bytes": (_output_dir(config) / "runs" / "history.jsonl").stat().st_size,
        "head_state": head.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "phase": phase,
        "epoch": epoch,
        "global_step": global_step,
        "batch_order": batches,
        "cursor": cursor,
        "rng_states": checkpoint_module.capture_rng_states(),
        "best_score": best_score,
        "metadata": metadata,
        "best_epoch": best_epoch,
        "phase_complete": phase_complete,
    })


def _restore_if_requested(config, head, metadata):
    resume = (config.get("training", {}) or {}).get("resume_from")
    if not resume:
        return None
    path = Path(resume)
    if not path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {path}")
    state = checkpoint_module.restore_training_state(path, metadata)
    head.load_state_dict(state["head_state"])
    checkpoint_module.restore_rng_states(state["rng_states"])
    return state


def _train_stage(head, dataset, val_dataset, config, phase, metadata, resume_state=None):
    """Train one stage; returns (head, optimizer, scheduler, metrics)."""
    training = config.get("training", {}) or {}
    epochs = int(training.get(f"{phase}_epochs", 10))
    batch_size = int(training.get("batch_size", 32))
    patience = int(training.get("early_stopping_patience", 3))
    entropy_weight = float(training.get("entropy_weight", 0.0))
    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("Epochs, batch size and patience must be positive")
    if val_dataset is None or val_dataset["count"] == 0:
        raise ValueError("A nonempty validation set is required")

    optimizer = _optimizer(head, config, phase)
    scheduler = _make_scheduler(optimizer, config, phase)
    batches = _batches(dataset, batch_size, training.get("seed", 42))

    best_score = float("-inf") if phase == "reward" else float("inf")
    best_epoch = -1
    start_epoch = 0
    start_cursor = 0
    global_step = 0

    if resume_state is not None and resume_state.get("phase") == phase:
        optimizer.load_state_dict(resume_state["optimizer_state"])
        if scheduler is not None and resume_state.get("scheduler_state") is not None:
            scheduler.load_state_dict(resume_state["scheduler_state"])
        start_epoch = resume_state.get("epoch", 0)
        start_cursor = resume_state.get("cursor", 0)
        global_step = resume_state.get("global_step", 0)
        best_score = resume_state.get("best_score", best_score)
        best_epoch = resume_state.get("best_epoch", -1)
        if resume_state.get("batch_order"):
            batches = resume_state["batch_order"]
        if resume_state.get("phase_complete"):
            head.load_state_dict(torch.load(_best_path(config, 1 if phase == "supervised" else 2),
                                           weights_only=True)["state"])
            return head, optimizer, scheduler, {"best_score": best_score, "epoch": best_epoch,
                                                "global_step": global_step}

    for epoch in range(start_epoch, epochs):
        for batch_index in range(start_cursor if epoch == start_epoch else 0, len(batches)):
            indices = batches[batch_index]
            if not indices:
                continue
            x = dataset["x"][indices]
            dims = dataset["dims"][indices]
            optimizer.zero_grad()
            logits = head(x, dims)
            if phase == "supervised":
                loss = functional.binary_cross_entropy_with_logits(logits, dataset["targets"][indices])
            else:
                loss = boundary.reward_loss(
                    logits, dataset["internal"][indices], dataset["external"][indices],
                    entropy_weight,
                )
            loss.backward()
            grad_norm = torch.linalg.vector_norm(torch.stack([
                parameter.grad.detach().norm() for parameter in head.parameters()
                if parameter.grad is not None
            ])).item()
            learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            global_step += 1
            _record_history(config, dict(event="batch", phase=phase, epoch=epoch + 1,
                                         step=global_step, loss=loss.item(),
                                         grad_norm=grad_norm, learning_rate=learning_rate))

            _save_state(config, head, optimizer, scheduler, phase, epoch, global_step,
                        batches, batch_index + 1, best_score, metadata, best_epoch)

        val_score = (_soft_cross_entropy(head, val_dataset) if phase == "supervised"
                     else _reward_validation_score(head, val_dataset, config))
        _record_history(config, dict(event="validation", phase=phase, epoch=epoch + 1,
                                     step=global_step, val_score=val_score))
        improved = (val_score < best_score if phase == "supervised" else val_score > best_score)
        if improved:
            best_score = val_score
            best_epoch = epoch
            _save_best(_best_path(config, 1 if phase == "supervised" else 2), head, val_score)
        stopped = epoch - best_epoch >= patience or epoch + 1 == epochs
        _save_state(config, head, optimizer, scheduler, phase, epoch + 1, global_step,
                    batches, 0, best_score, metadata, best_epoch, stopped)
        if stopped:
            break

    head.load_state_dict(torch.load(_best_path(config, 1 if phase == "supervised" else 2),
                                   weights_only=True)["state"])
    return head, optimizer, scheduler, {"best_score": best_score, "epoch": best_epoch,
                                        "global_step": global_step}


def _validation_questions(config):
    visible = read_json(_output_dir(config) / "agent_visible.json")
    return [entry for entry in visible.values() if entry.get("split") == "validation"]


def _reward_validation_score(head, dataset, config):
    selection = config.get("training", {}).get("reward_selection", "live")
    if selection == "fixed_state":
        with torch.no_grad():
            probability = torch.sigmoid(head(dataset["x"], dataset["dims"]))
            selected = probability >= config.get("deployment", {}).get("threshold", 0.5)
            return torch.where(selected, dataset["internal"], dataset["external"]).mean().item()
    if selection != "live":
        raise ValueError("reward_selection must be live or fixed_state")
    return _try_live_utility(head, config)


def _try_live_utility(head, config):
    """Measure deployment utility; surface unavailable or unresolved validation."""
    extractor = features_module.FeatureExtractor(config)
    judge = make_judge(config, _output_dir(config))
    questions = _validation_questions(config)
    if not questions:
        raise ValueError("No live validation questions")
    policy = eval_module.make_learned_policy(head, extractor, config)
    report = eval_module.evaluate_live(questions, {"learned": policy}, judge, config)
    result = report["aggregates"]["learned"]
    if result["pending"]:
        raise ValueError("Resolve uncertain validation judgments before selecting a model")
    return result["utility"]


def train(config):
    """Run the two-stage boundary-head training, honoring a resume checkpoint."""
    training = config.get("training", {}) or {}
    seed = int(training.get("seed", 42))
    torch.manual_seed(seed)
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)

    enabled = _enabled_dimensions(config)
    train_labels = _load_artifact(config, "train_labels", "labels/labels.json")
    train_features = _load_artifact(config, "train_features", "features/features.json")
    val_labels = _load_artifact(config, "validation_labels", "labels/validation_labels.json",
                                required=False)
    val_features = _load_artifact(config, "validation_features", "features/validation_features.json",
                                  required=False) or train_features
    val_labels = train_labels if val_labels is None else val_labels

    feature_version = _verify_versions(config, train_features, val_features, train_labels + val_labels)

    train_set = _build_dataset(train_features, train_labels, enabled, "train")
    val_set = _build_dataset(val_features, val_labels, enabled, "validation")
    if val_set is not None:
        _assert_split_isolation(train_set["question_ids"], val_set["question_ids"])

    if train_set["count"] == 0:
        raise ValueError("no training samples remain after filtering to enabled capabilities")

    feature_dim = train_features.get("dim")
    head = boundary.BoundaryHead(feature_dim)

    metadata = checkpoint_module.metadata_from_config(
        config, feature_version=feature_version, label_version=train_labels[0].get("judge_version")
    )
    metadata["dataset_digest"] = digest([train_features, val_features, train_labels, val_labels])
    resume_state = _restore_if_requested(config, head, metadata)
    _prepare_history(config, resume_state)

    run_id = training.get("run_id") or "default"
    write_json(_output_dir(config) / "runs" / "train_config.json", config)

    metrics = {}
    if resume_state is not None and resume_state.get("phase") == "supervised":
        head, _, _, stage_one = _train_stage(
            head, train_set, val_set, config, "supervised", metadata, resume_state)
        metrics["stage_one"] = stage_one
        _reload_best_stage_one(head, config)
    elif resume_state is not None and resume_state.get("phase") == "reward":
        metrics["stage_one"] = {"resumed": True}
    else:
        head, _, _, stage_one = _train_stage(
            head, train_set, val_set, config, "supervised", metadata)
        metrics["stage_one"] = stage_one
        _reload_best_stage_one(head, config)

    # Fresh stage two starts from stage one; resumes retain their own weights.
    resume_for_reward = resume_state if (resume_state and resume_state.get("phase") == "reward") else None
    head, _, _, stage_two = _train_stage(
        head, train_set, val_set, config, "reward", metadata, resume_for_reward)

    stage_two_score = _reward_validation_score(head, val_set, config)
    stage_one_head = boundary.BoundaryHead(feature_dim)
    _reload_best_stage_one(stage_one_head, config)
    stage_one_score = _reward_validation_score(stage_one_head, val_set, config)
    selected_stage = 2 if stage_two_score > stage_one_score else 1
    if selected_stage == 1:
        head.load_state_dict(stage_one_head.state_dict())
    checkpoint_module._atomic_save(_output_dir(config) / "runs" / "selected_head.pt", {
        "state": head.state_dict(), "metadata": metadata, "selected_stage": selected_stage,
        "hidden_size": feature_dim,
        "trained_dimensions": sorted({DIMENSIONS[index] for index in train_set["dims"].tolist()}),
    })

    metrics["stage_two"] = stage_two
    metrics["selection_metric"] = training.get("reward_selection", "live")
    metrics["candidate_utilities"] = {"stage_one": stage_one_score, "stage_two": stage_two_score}
    metrics["selected_stage"] = selected_stage
    metrics["stage_one_retained"] = str(_best_path(config, 1))
    metrics["stage_two_retained"] = str(_best_path(config, 2))
    write_json(_output_dir(config) / "runs" / f"metrics_{run_id}.json", metrics)

    return {"head": head, "metrics": metrics}
