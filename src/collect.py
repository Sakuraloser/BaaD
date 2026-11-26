"""Collect bounded tool-use decision trees and export counterfactual routing labels."""

import json
import math
import random
from pathlib import Path

from . import data, harness
from .tree_storage import expand, save_tree
from .client import ChatClient
from .judge import Judge
from .labels import sigmoid
from .snapshot import DIMENSIONS, Snapshot
from .storage import digest, read_json, write_json

DECIDE = ('Return one JSON object: {"answer":"final answer"} if ready, or '
          '{"subtask":"task to perform","capability":"enabled dimension",'
          '"tool_name":"available tool","arguments":{...}} to request a tool.')
FINAL = 'Solve the remaining problem without tools. Return only {"answer":"final answer"}.'
INTERNAL = 'Perform the requested subtask yourself without tools. Give the subtask result.'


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


def message(role, content):
    return {"role": role, "content": content}


def build_tree(question, reference, config, policy, judge, directory):
    settings = config["collection"]
    depth = settings["max_calls"]
    seed = settings["seed"]
    initial = harness._question_messages(question, config)

    tools = harness._available(config)
    dimensions = settings.get("enabled_dimensions", DIMENSIONS)
    if not dimensions or not set(dimensions).issubset(DIMENSIONS):
        raise ValueError("Expected registered, nonempty collection.enabled_dimensions")
    decision_prompt = (f"{DECIDE} Available tools: {', '.join(tools)}. "
                       f"Enabled dimensions: {', '.join(dimensions)}.")
    if "search" in tools:
        decision_prompt += ' For search supply queries (list of strings); for fetch supply title.'

    def cached(key, produce):
        path = directory / (key + ".json")
        if path.exists():
            return read_json(path)
        value = produce()
        write_json(path, value)
        return value

    def visit(route, history, incoming, repair=False):
        budget = depth - len(route)
        prompt = history + [message("user", decision_prompt if budget else FINAL)]
        response = cached(route + ("_repair_decision" if repair else "_decision"), lambda: policy.complete(prompt, seed))
        transcript = prompt + [message("assistant", response["content"] or "")]
        usage = response["usage"]
        cost = incoming + usage["prompt_tokens"] + usage["completion_tokens"]
        node = {"messages": transcript, "usage": usage, "edge_tokens": cost}
        try:
            obj = json.loads(response["content"] or "")
        except ValueError:
            obj = harness._extract_json_object(response["content"] or "")
        obj = obj if isinstance(obj, dict) else {}
        tool_name = obj.get("tool_name")
        dimension = obj.get("capability")
        if (tool_name not in tools or dimension not in dimensions or not budget or "answer" in obj or not isinstance(obj.get("subtask"), str)
                or not obj["subtask"].strip() or not isinstance(obj.get("arguments"), dict)):
            answer = str(obj.get("answer") or "") if obj.get("answer") != 0 else "0"
            if not answer and not repair:
                feedback = "Invalid response format. Return one JSON object matching the requested schema."
                return visit(route, transcript + [message("user", feedback)], cost, repair=True)
            node.update(answer=answer, termination="answered" if answer else "invalid_output",
                        **judge.score(question["question"], reference, answer))
            return node
        obs = None
        if tool_name in ("math_calc", "pybox"):
            # Probe once before forking. Only E receives the successful result.
            obs = cached(route + ("_repair_probe" if repair else "_probe"),
                         lambda: harness.execute_tool(tool_name, obj["arguments"], config))
            if obs["status"] == "infrastructure":
                raise RuntimeError(obs["error"])
            if obs["status"] != "ok":
                if not repair:
                    feedback = "Invalid math_calc call: " + str(obs.get("error")) + ". Use explicit multiplication (4*x), listed operations and valid expressions only. If no operation fits, solve internally and return answer JSON."
                    if tool_name == "pybox":
                        feedback = "Python execution failed: " + str(obs["error"]) + ". Correct the code or answer directly."
                    return visit(route, transcript + [message("user", feedback)], cost, repair=True)
                node.update(answer="", termination="invalid_tool_proposal", observation=obs,
                            judge={"status":"uncertain","correct":None,"reason":"Invalid tool proposal after repair"},
                            judge_version=judge.version, judge_usage=[])
                return node
        snap = Snapshot(question_id=question["id"], split=question["split"], messages=transcript,
                        dimension=dimension, subtask=obj["subtask"], tool_name=tool_name,
                        tool_arguments=obj["arguments"], remaining_calls=budget,
                        versions=harness._protocol_versions(config), original_decision="E")
        snap.save(Path(config["output_dir"]) / "snapshots" / (snap.checkpoint_id + ".json"))
        node.update(checkpoint_id=snap.checkpoint_id, children={})
        internal_prompt = transcript + [message("user", INTERNAL)]
        result = cached(route + "_I", lambda: policy.complete(internal_prompt, seed))
        node["internal_usage"] = result["usage"]
        internal = internal_prompt + [message("assistant", result["content"] or "")]
        node["children"]["I"] = visit(route + "I", internal,
                                      sum(result["usage"][k] for k in ("prompt_tokens", "completion_tokens")))

        def execute():
            obs = harness.execute_tool(tool_name, obj["arguments"], config)
            if obs["status"] == "infrastructure":
                raise RuntimeError(obs["error"])
            return obs

        if obs is None:
            obs = cached(route + "_E", execute)
        node["observation"] = obs
        external = transcript + [message("user", harness._observation_content(obs))]
        node["children"]["E"] = visit(route + "E", external, 0)
        return node

    if "pybox" in tools:
        from .retool import collect_branches
        return collect_branches(question, reference, config, policy, judge, cached)
    return visit("", initial, 0)


LABEL_MODES = ("weighted", "internal")


def summarize(tree, question, reward, mode="weighted"):
    if mode not in LABEL_MODES:
        raise ValueError(f"Unknown node label mode: {mode}")
    weight, scale, temp = (reward[k] for k in ("cost_weight", "reference_tokens", "label_temperature"))
    paths, labels, pending = [], [], []

    def dfs(node, route, prefix):
        cost = node["edge_tokens"]
        if "children" not in node:
            y = node["judge"]["correct"]
            total = prefix + cost
            value = None if y is None else y - weight * total / scale
            paths.append(dict(route=route, tokens=total, correct=y, reward=value))
            return y, cost, 1
        branches = {}
        for action, child in node["children"].items():
            acc, tokens, count = dfs(child, route + action, prefix + cost)
            branches[action] = dict(accuracy=acc, tokens=tokens, count=count,
                                    reward=None if acc is None else acc - weight * tokens / scale)
        i, e = branches["I"], branches["E"]
        accuracy = None
        if i["reward"] is None or e["reward"] is None:
            pending.append(node["checkpoint_id"])
        else:
            accuracy = (i["accuracy"] + e["accuracy"]) / 2
            labels.append(dict(checkpoint_id=node["checkpoint_id"], split=question["split"],
                               target=sigmoid((i["reward"] - e["reward"]) / temp),
                               branches=branches, label_mode=mode, data_digest=digest(node),
                               reward_config=dict(cost_weight=weight, reference_tokens=scale, temperature=temp)))
        if mode == "internal":
            return i["accuracy"], cost + i["tokens"], i["count"]
        return accuracy, cost + (i["tokens"] + e["tokens"]) / 2, i["count"] + e["count"]

    dfs(tree, "", 0)
    base = next(p for p in paths if "E" not in p["route"])
    for path in paths:
        path["base_route"] = base["route"]
        path["delta_base"] = (path["reward"] - base["reward"]
                              if None not in (path["reward"], base["reward"]) else None)
    return paths, labels, pending


def write_labels(out, labels, pending):
    write_json(out / "labels.json", labels)
    for split in ("train", "validation", "test"):
        write_json(out / (split + "_labels.json"), [v for v in labels if v["split"] == split])
    write_json(out / "pending.json", pending)


def relabel(config, mode):
    """Rebuild node labels from the trees in the last completed collection."""
    if mode not in LABEL_MODES:
        raise ValueError(f"Unknown node label mode: {mode}")
    root = Path(config["output_dir"])
    ids = read_json(root / "labels" / "coverage.json")["questions"]
    labels, pending = [], []
    for qid in ids:
        record = read_json(root / "trees" / (qid + ".json"))
        record = expand(root, record)
        tree = record["root"]
        _, resolved, missing = summarize(tree, record, record["reward_config"], mode)
        leaf = tree
        while "children" in leaf:
            leaf = leaf["children"]["I"]
        labels.extend(dict(label, judge_version=leaf["judge_version"]) for label in resolved)
        pending.extend(missing)
    out = root / "labels" / mode
    write_labels(out, labels, pending)
    return dict(output_dir=str(out), questions=len(ids), resolved=len(labels), pending=len(pending))


def collect(config):
    """Build decision trees and export routing labels."""
    if config["collection"].get("mode", "tree") != "tree":
        raise ValueError("Only tree collection is supported")
    settings, reward = config["collection"], config["reward"]
    if settings["repetitions"] != 1 or settings["max_calls"] < 0:
        raise ValueError("Tree collection requires one execution and a nonnegative depth")
    for key in ("reference_tokens", "label_temperature", "cost_weight"):
        v = reward[key]
        if not math.isfinite(v) or v < 0 or (key != "cost_weight" and v == 0):
            raise ValueError("Invalid reward setting: " + key)
    root = Path(config["output_dir"])
    if "pybox" in harness._available(config):
        probe = harness.execute_tool("pybox", {"code":"from math import comb; print(comb(7,3))"}, config)
        if probe["status"] != "ok" or probe["result"].strip() != "35":
            raise RuntimeError(f"pybox preflight failed: {probe}")
        print("[preflight] pybox verified", flush=True)
    if harness._math_mode(config):
        from tools.math_calc import run
        if run(operation="calculate", expression="1/2+1/2") != "1":
            raise RuntimeError("math worker preflight returned an incorrect result")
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
    judge = Judge(_judge_client(config), root / "judge_cache", config["judge"]["max_attempts"])
    labels, pending, path_costs, node_costs = [], [], [], []
    leaves = 0
    for qid in ids:
        question = visible[qid]
        key = digest([question, settings, config["tools"], config["model"], config["policy"], "math-contract-v2", DECIDE, INTERNAL, FINAL])
        tree = build_tree(question, private[qid]["answer"], config, policy, judge, root / "cache" / key)
        paths, resolved, missing = summarize(tree, question, reward)
        save_tree(root, dict(question_id=qid, split=question["split"],
                   root=tree, paths=paths, reward_config=reward, continuation_internal_probability=0.5))
        labels.extend(dict(label, judge_version=judge.version) for label in resolved)
        pending.extend(missing)
        leaves += len(paths)
        if question["split"] == "train":
            path_costs.extend(p["tokens"] for p in paths)
            for path in paths:
                node, remaining = tree, path["tokens"]
                for action in path["route"]:
                    remaining -= node["edge_tokens"]
                    node_costs.append(remaining)
                    node = node["children"][action]
    out = root / "labels"
    write_labels(out, labels, pending)

    def stats(values):
        if not values:
            return None
        return dict(count=len(values), p99_tokens=sorted(values)[math.ceil(.99 * len(values)) - 1],
                    fraction_above_one=sum(reward["cost_weight"] * c > reward["reference_tokens"]
                                           for c in values) / len(values))

    coverage = dict(questions=ids, leaves=leaves, resolved=len(labels), pending=len(pending),
                    train_path_cost=stats(path_costs), train_node_suffix_cost=stats(node_costs))
    write_json(out / "coverage.json", coverage)
    return coverage
