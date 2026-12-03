"""Local decision metrics and whole-question policy evaluation.

Two views on the trained boundary head:

* :func:`evaluate_checkpoints` scores the head on held-out decision states:
  soft-label cross entropy / MSE, the predicted ``b`` distribution, per-capability
  coverage, and the measured branch reward selected by the locked threshold.
* :func:`evaluate_live` re-runs whole original questions under each comparison
  policy (fixed internal / external, seeded random, original frozen policy and
  the learned head), judges final answers with the pinned evaluator, and reports
  judge accuracy, EM/F1, tokens, net utility, tool calls, failures and latency,
  with judge usage accounted separately and bootstrap confidence intervals over
  original question IDs.
"""

import math
import re
from pathlib import Path

import torch
from torch.nn import functional as functional

from ..collect import harness
from ..collect.snapshot import DIMENSIONS
from ..collect.storage import digest, read_json, write_json

_DIMENSION_INDEX = {name: index for index, name in enumerate(DIMENSIONS)}


# --------------------------------------------------------------------------- #
# Policy builders
# --------------------------------------------------------------------------- #
def internal_policy(snapshot, config):
    """Always take the internal branch."""
    return "I"


def external_policy(snapshot, config):
    """Always take the external branch."""
    return "E"


def make_random_policy(seed=0):
    """Seeded random routing: a deterministic coin per checkpoint."""
    def policy(snapshot, config):
        bit = int(digest([snapshot.checkpoint_id, seed])[:8], 16) % 2
        return "I" if bit == 0 else "E"
    return policy


def original_policy(snapshot, config):
    """The frozen policy's own behaviour: external when it proposed a tool."""
    return snapshot.original_decision


def make_learned_policy(head, extractor, config):
    """Route with the boundary head under the locked deployment threshold."""
    threshold = float(config.get("deployment", {}).get("threshold", 0.5))

    def policy(snapshot, config):
        enabled = config.get("training", {}).get("enabled_dimensions") or config.get(
            "collection", {}).get("enabled_dimensions", [])
        if snapshot.dimension not in enabled:
            return None
        feature = torch.tensor(extractor.encode(snapshot), dtype=torch.float32).unsqueeze(0)
        dimension = torch.tensor([_DIMENSION_INDEX[snapshot.dimension]], dtype=torch.long)
        with torch.no_grad():
            logit = head(feature, dimension)
            probability = torch.sigmoid(logit).item()
        return "I" if probability >= threshold else "E"

    return policy


def _default_policies(head, extractor, config):
    return {
        "internal": internal_policy,
        "external": external_policy,
        "seeded_random": make_random_policy(config.get("deployment", {}).get("seed", 0)),
        "original": original_policy,
        "learned": make_learned_policy(head, extractor, config),
    }


# --------------------------------------------------------------------------- #
# Fixed-state checkpoint evaluation
# --------------------------------------------------------------------------- #
def _join_checkpoints(features, labels):
    rows = {row["checkpoint_id"]: row for row in features.get("rows", [])}
    feature_dim = features.get("dim")
    joined = []
    for label in labels:
        row = rows.get(label["checkpoint_id"])
        if row is None:
            continue
        if row["dimension"] not in _DIMENSION_INDEX:
            continue
        joined.append((label, row))
    return joined, feature_dim


def _histogram(values, bins=10):
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, max(0, int(math.floor(float(value) * bins))))
        counts[index] += 1
    return counts


def evaluate_checkpoints(head, features, labels, config):
    """Score the head on held-out decision states and return a report dict."""
    joined, feature_dim = _join_checkpoints(features, labels)
    if not joined:
        return {"count": 0, "note": "no joined checkpoint samples"}

    head.eval()
    device = next(head.parameters()).device
    threshold = float(config.get("deployment", {}).get("threshold", 0.5))

    xs, dims, targets, branches = [], [], [], []
    metadata = []
    for label, row in joined:
        xs.append(row["feature"])
        dims.append(_DIMENSION_INDEX[row["dimension"]])
        targets.append(float(label["target"]))
        branches.append(label["branches"])
        metadata.append({"checkpoint_id": label["checkpoint_id"],
                         "question_id": row["question_id"], "split": row["split"],
                         "dimension": row["dimension"]})

    x_tensor = torch.tensor(xs, dtype=torch.float32, device=device)
    dim_tensor = torch.tensor(dims, dtype=torch.long, device=device)
    target_tensor = torch.tensor(targets, dtype=torch.float32, device=device)

    with torch.no_grad():
        logits = head(x_tensor, dim_tensor)
        probabilities = torch.sigmoid(logits)
        bce = functional.binary_cross_entropy_with_logits(logits, target_tensor).item()
        mse = functional.mse_loss(probabilities, target_tensor).item()

    probabilities = probabilities.detach().cpu().tolist()
    logits = logits.detach().cpu().tolist()

    fixed_state_utility = 0.0
    count = len(probabilities)
    for probability, branch in zip(probabilities, branches):
        decision = "I" if probability >= threshold else "E"
        fixed_state_utility += branch[decision]["reward"]

    coverage = {}
    for item in metadata:
        coverage[item["dimension"]] = coverage.get(item["dimension"], 0) + 1

    return {
        "count": count,
        "bce": bce,
        "target_mse": mse,
        "probability_histogram": _histogram(probabilities),
        "dimension_coverage": coverage,
        "threshold": threshold,
        "fixed_state_utility": fixed_state_utility / count if count else 0.0,
        "whole_question_utility": None,  # reported by evaluate_live; not summable from checkpoints
        "samples": [dict(item, probability=prob, logit=logit)
                    for item, prob, logit in zip(metadata, probabilities, logits)],
    }


# --------------------------------------------------------------------------- #
# Live whole-question evaluation
# --------------------------------------------------------------------------- #
def _normalize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


def _em(prediction, reference):
    prediction = _normalize(prediction)
    reference = _normalize(reference)
    if reference in ("yes", "no"):
        first = prediction.split()[0] if prediction.split() else ""
        return first == reference
    return prediction == reference


def _token_f1(prediction, reference):
    prediction_tokens = _normalize(prediction).split()
    reference_tokens = _normalize(reference).split()
    if not prediction_tokens or not reference_tokens:
        return 1.0 if prediction_tokens == reference_tokens else 0.0
    common = set(prediction_tokens) & set(reference_tokens)
    if not common:
        return 0.0
    precision = sum(1 for token in prediction_tokens if token in common) / len(prediction_tokens)
    recall = sum(1 for token in reference_tokens if token in common) / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def _private_references(config):
    root = Path(config.get("output_dir") or config.get("data", {}).get("output_dir") or "data")
    return read_json(root / "private_references.json")


def _report_dir(config):
    root = Path(config.get("output_dir") or config.get("data", {}).get("output_dir") or "data")
    return root / "reports"


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _bootstrap_mean(samples, iterations=1000, seed=0):
    import random

    if not samples:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    means = []
    n = len(samples)
    for _ in range(iterations):
        draw = [samples[rng.randrange(n)] for _ in range(n)]
        means.append(_mean(draw))
    means.sort()
    lower = means[int(0.025 * iterations)]
    upper = means[int(0.975 * iterations)]
    return _mean(means), lower, upper


def _latency(events):
    total = 0.0
    for event in events:
        observation = event.get("observation")
        if isinstance(observation, dict):
            total += float(observation.get("elapsed", 0.0))
    return total


def evaluate_live(questions, policies, judge, config):
    """Run every policy on every original question, judge, and report metrics."""
    reward = config.get("reward", {})
    cost_weight = reward.get("cost_weight", 0.0)
    reference_tokens = reward.get("reference_tokens", 1000)
    private = _private_references(config)

    per_question = []
    for name, policy in policies.items():
        for question in questions:
            question_id = question["id"]
            reference = private.get(question_id, {})
            gold = reference.get("answer", "")

            import time
            started = time.monotonic()
            outcome = harness.run_question(question, policy, config)
            elapsed = time.monotonic() - started
            candidate = outcome["final_answer"] or ""
            judged = judge.score(gold, candidate)

            tokens = (outcome["usage"].get("prompt_tokens", 0)
                      + outcome["usage"].get("completion_tokens", 0))
            correct = judged["judge"].get("correct")
            utility = None
            if correct is not None:
                utility = correct - cost_weight * tokens / reference_tokens

            per_question.append({
                "policy": name,
                "question_id": question_id,
                "split": question.get("split"),
                "final_answer": candidate,
                "termination": outcome["termination"],
                "tokens": tokens,
                "usage": outcome["usage"],
                "tool_calls": outcome["usage"].get("tool_calls", 0),
                "latency": elapsed,
                "correct": correct,
                "judge_status": judged["judge"]["status"],
                "judge_usage": judged["judge_usage"],
                "utility": utility,
                "em": _em(candidate, gold),
                "f1": _token_f1(candidate, gold),
            })

    aggregates = {}
    for name in policies:
        rows = [row for row in per_question if row["policy"] == name]
        resolved = [row for row in rows if row["correct"] is not None]
        pending = [row for row in rows if row["correct"] is None]
        resolved_accuracy = _mean([row["correct"] for row in resolved])
        mean, lower, upper = _bootstrap_mean([row["correct"] for row in resolved])
        low_bound = _mean([0 if row["correct"] is None else row["correct"] for row in rows])
        high_bound = _mean([1 if row["correct"] is None else row["correct"] for row in rows])
        aggregates[name] = {
            "questions": len(rows),
            "resolved": len(resolved),
            "pending": len(pending),
            "judge_accuracy": resolved_accuracy,
            "judge_accuracy_bootstrap": {"mean": mean, "lower": lower, "upper": upper},
            "accuracy_bounds": {"lower": low_bound, "upper": high_bound},
            "em": _mean([row["em"] for row in rows]),
            "f1": _mean([row["f1"] for row in rows]),
            "tokens": _mean([row["tokens"] for row in rows]),
            "utility": _mean([row["utility"] for row in rows if row["utility"] is not None]),
            "tool_calls": _mean([row["tool_calls"] for row in rows]),
            "utility_bounds": {
                "lower": _mean([(row["correct"] or 0) - cost_weight * row["tokens"] / reference_tokens for row in rows]),
                "upper": _mean([(1 if row["correct"] is None else row["correct"]) - cost_weight * row["tokens"] / reference_tokens for row in rows]),
            },
            "failures": sum(1 for row in rows if row["termination"] != "completed"),
            "latency": _mean([row["latency"] for row in rows]),
            "judge_tokens": sum(
                sum(usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
                    for usage in row["judge_usage"])
                for row in rows
            ),
        }

    report = {
        "config": {
            "threshold": config.get("deployment", {}).get("threshold", 0.5),
            "cost_weight": cost_weight,
            "reference_tokens": reference_tokens,
        },
        "policies": list(policies),
        "aggregates": aggregates,
    }
    report_dir = _report_dir(config)
    write_json(report_dir / "eval_live_per_question.json", per_question)
    write_json(report_dir / "eval_live.json", report)
    return report
