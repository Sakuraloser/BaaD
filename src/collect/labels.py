"""Score repeated trajectories and generate a question-level soft label."""

import math
from statistics import mean

from .storage import digest


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


def summarize_pair(record, *, null_as_wrong=False):
    reward = record["reward_config"]
    weight, scale, temperature = (reward[k] for k in ("cost_weight", "reference_tokens",
                                                       "label_temperature"))
    branches = {}
    tracks = {
        action: runs if isinstance(runs, list) else [runs]
        for action, runs in record["tracks"].items()
    }
    has_judgment = False
    for action, runs in tracks.items():
        scores = [run["judge"]["correct"] for run in runs]
        has_judgment |= any(score is not None for score in scores)
        if null_as_wrong:
            scores = [0 if score is None else score for score in scores]
        correct = mean(scores) if None not in scores else None
        tokens = mean(run["usage"]["prompt_tokens"] + run["usage"]["completion_tokens"]
                      for run in runs)
        utility = None if correct is None else correct - weight * tokens / scale
        branches[action] = dict(accuracy=correct, tokens=tokens, count=len(runs), reward=utility)
    internal, external = branches["I"]["reward"], branches["E"]["reward"]
    paths = [dict(route=action, tokens=branch["tokens"], correct=branch["accuracy"], count=branch["count"],
                  reward=branch["reward"], base_route="I",
                  delta_base=None if internal is None or branch["reward"] is None
                  else branch["reward"] - internal)
             for action, branch in branches.items()]
    if not has_judgment or internal is None or external is None:
        return paths, None
    return paths, dict(
        checkpoint_id=record["checkpoint_id"], split=record["split"],
        target=sigmoid((internal - external) / temperature), branches=branches,
        data_digest=digest(record["tracks"]),
        judge_version=tracks["I"][0]["judge_version"],
        reward_config=dict(cost_weight=weight, reference_tokens=scale, temperature=temperature),
    )
