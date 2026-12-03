"""Collect independent ReTool comparisons and export routing labels."""

import math
import random
from pathlib import Path

from . import data, harness
from .client import ChatClient
from .judge import Judge, load_prompts
from .labels import summarize_pair
from .retool import ANSWER_PROMPT, EXTERNAL_PROMPT, INTERNAL_PROMPT, PAIR_PROTOCOL, run_reasoning, tool_budget
from .snapshot import DIMENSIONS, Snapshot
from .storage import digest, read_json, write_json


def _judge_client(config):
    judge = config.get("judge", {})
    url = judge.get("endpoint")
    model = judge.get("model_version") or judge.get("model")
    if not url or not model:
        raise ValueError("judge.endpoint and judge.model_version must be configured")
    return ChatClient(
        url=url,
        model=model,
        key_env=judge.get("key_env", "BAAS_JUDGE_API_KEY"),
        temperature=judge.get("temperature", 0.0),
        thinking=judge.get("thinking", False),
    )


def make_judge(config, root):
    if config.get("tools", {}).get("backend") == "pybox":
        from .math_judge import MathJudge
        return MathJudge()
    prompt = load_prompts(config.get("collection", {}).get("prompt_file"))["judge"]
    return Judge(_judge_client(config), root / "judge_cache",
                 attempts=int(config["judge"].get("max_attempts", 3)), prompt=prompt)


def _write_labels(out, labels, pending):
    write_json(out / "labels.json", labels)
    for split in ("train", "validation", "test"):
        write_json(out / (split + "_labels.json"), [v for v in labels if v["split"] == split])
    write_json(out / "pending.json", pending)

def _export_labels(root, ids, results):
    labels, pending = [], []
    runs = 0
    for checkpoint_id, label, count in results:
        runs += count
        if label is None:
            pending.append(checkpoint_id)
        else:
            labels.append(label)
    out = root / "labels"
    _write_labels(out, labels, pending)
    coverage = dict(mode="retool_pair", questions=ids, tracks=2 * len(ids), runs=runs,
                    resolved=len(labels), pending=len(pending))
    write_json(out / "coverage.json", coverage)
    return coverage


def relabel(config):
    """Rebuild labels from the last completed pair collection."""
    root = Path(config["output_dir"])
    coverage = read_json(root / "labels" / "coverage.json")
    if coverage.get("mode") != "retool_pair":
        raise ValueError("Offline relabeling requires a completed ReTool pair collection")
    ids = coverage["questions"]
    records = (read_json(root / "pairs" / f"{digest(qid)}.json") for qid in ids)
    def scored_records():
        for record in records:
            paths, label = summarize_pair(record)
            yield record["checkpoint_id"], label, sum(path["count"] for path in paths)

    results = scored_records()
    return _export_labels(root, ids, results)


def collect_pair(question, reference, config, policy, judge, root):
    versions = dict(harness._protocol_versions(config), comparison=PAIR_PROTOCOL)
    snapshot = Snapshot(
        question["id"], question["split"], harness._question_messages(question, config),
        "arithmetic", "Solve the full question", "pybox", {},
        tool_budget(config["collection"]), versions,
    )
    snapshot.messages[0]["content"] = ANSWER_PROMPT
    snapshot.save(root / "snapshots" / f"{snapshot.checkpoint_id}.json")
    settings = config["collection"]
    # Increasing the repeat count preserves the cache addresses of earlier repeats.
    cache_settings = dict(settings, repetitions=1)
    prompts = cache_settings.pop("prompts", {})
    cache_settings.pop("prompt_file", None)
    cache_key = digest(["render-query-v1",question, versions, config["model"], config["policy"], config["tools"],
                        cache_settings, ANSWER_PROMPT, prompts.get("internal", INTERNAL_PROMPT),
                        prompts.get("external", EXTERNAL_PROMPT)])
    tracks = {"I": [], "E": []}
    for action, runs in tracks.items():
        route_cache = root / "cache" / cache_key / action
        for repeat in range(settings.get("repetitions", 1)):
            seed = settings["seed"] + repeat
            directory = route_cache / str(repeat) if repeat else route_cache

            def cached(key, produce):
                path = directory / f"{key}.json"
                if path.exists():
                    return read_json(path)
                value = produce()
                write_json(path, value)
                return value

            result = run_reasoning(question, config, policy, action == "E", cached, seed)
            if result["termination"] != "answered":
                result.update(judge=dict(status="uncertain", correct=None, reason=result["termination"]),
                              judge_version=judge.version, judge_usage=[])
            runs.append(dict(result, seed=seed))

    answered = [run for runs in tracks.values() for run in runs if run["termination"] == "answered"]
    judgments = judge.batch_eq([reference] * len(answered), [run["answer"] for run in answered])
    for run, judgment in zip(answered, judgments, strict=True):
        run.update(judgment)

    record = dict(question_id=question["id"], split=question["split"],
                  checkpoint_id=snapshot.checkpoint_id, tracks=tracks,
                  reward_config=config["reward"])
    paths, label = summarize_pair(record)
    record["paths"] = paths
    write_json(root / "pairs" / f"{digest(question['id'])}.json", record)
    return snapshot.checkpoint_id, label


def collect(config):
    """Run the configured comparison and export routing labels."""
    settings = config["collection"]
    if settings.get("mode", "retool_pair") != "retool_pair":
        raise ValueError("Only retool_pair collection is supported")
    reward = config["reward"]
    if (
        harness._available(config) != ("pybox",)
        or "arithmetic" not in settings.get("enabled_dimensions", DIMENSIONS)
    ):
        raise ValueError("retool_pair requires the pybox backend and arithmetic dimension")
    repetitions = settings.get("repetitions", 1)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("collection.repetitions must be a positive integer")
    prompt_config = load_prompts(settings.get("prompt_file"))
    if settings.get("prompt_file"):
        prompts = {route: prompt_config.get(route) for route in ("internal", "external")}
        if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts.values()):
            raise ValueError("Internal and external prompts must be nonempty strings")
        for route, prompt in prompts.items():
            if "{query}" not in prompt:
                raise ValueError(f"Prompt {route} must contain {{query}}")
            try:
                prompt.format(query="")
            except (KeyError, IndexError, ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid template for prompt {route}: {exc}") from exc
        settings = dict(settings, prompts=prompts)
        config = dict(config, collection=settings)
    budget = tool_budget(settings)
    if budget is not None and budget < 0:
        raise ValueError("max_calls must be nonnegative")
    for key in ("reference_tokens", "label_temperature", "cost_weight"):
        v = reward[key]
        if not math.isfinite(v) or v < 0 or (key != "cost_weight" and v == 0):
            raise ValueError("Invalid reward setting: " + key)
    root = Path(config["output_dir"])
    probe = harness.execute_tool("pybox", {"code": "from math import comb; print(comb(7,3))"}, config)
    if probe["status"] != "ok" or probe["result"].strip() != "35":
        raise RuntimeError(f"pybox preflight failed: {probe}")
    print("[preflight] pybox verified", flush=True)
    manifest = data.prepare_dataset(config)
    visible = read_json(root / "agent_visible.json")
    private = read_json(root / "private_references.json")
    ids = [q for split in settings["splits"] for q in manifest["splits"][split]]
    limit = settings.get("sample_size")
    if limit is not None:
        if limit < 1:
            raise ValueError("sample_size must be positive")
        ids = random.Random(settings["seed"]).sample(sorted(ids), min(limit, len(ids)))
    policy = harness._policy_client(config)
    judge = make_judge(config, root)
    results = (
        (*collect_pair(visible[qid], private[qid]["answer"], config, policy, judge, root),
         2 * repetitions)
        for qid in ids
    )
    return _export_labels(root, ids, results)
