import argparse
import math
from statistics import mean

from .storage import digest, read_json, write_json


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


def make_label(records, cost_weight, reference_tokens=1000, temperature=0.1):
    if not all(math.isfinite(value) for value in (cost_weight, reference_tokens, temperature)):
        raise ValueError("Reward settings must be finite")
    if cost_weight < 0 or reference_tokens <= 0 or temperature <= 0:
        raise ValueError("Invalid reward settings")
    identities = {record["checkpoint_id"] for record in records}
    versions = {record["judge_version"] for record in records}
    if len(identities) != 1 or len(versions) != 1:
        raise ValueError("Records must share one checkpoint and judge version")
    summaries = {}
    repetitions = {}
    for branch in ("I", "E"):
        selected = [record for record in records if record["branch"] == branch]
        repetitions[branch] = {record["repeat"] for record in selected}
        if not selected or len(repetitions[branch]) != len(selected):
            raise ValueError("Missing branch or duplicate repetitions")
        rewards = []
        for record in selected:
            if record["judge"]["status"] != "ok":
                raise ValueError("Unresolved judge result")
            correct = record["judge"]["correct"]
            tokens = record["tokens"]
            if type(correct) is not int or correct not in (0, 1):
                raise ValueError("Correctness must be a binary integer")
            if type(tokens) is not int or tokens < 0:
                raise ValueError("Token cost must be a nonnegative integer")
            rewards.append(correct - cost_weight * tokens / reference_tokens)
        summaries[branch] = {
            "reward": mean(rewards), "count": len(selected),
            "accuracy": mean(record["judge"]["correct"] for record in selected),
            "tokens": mean(record["tokens"] for record in selected),
        }
    if repetitions["I"] != repetitions["E"] or len(records) != sum(item["count"] for item in summaries.values()):
        raise ValueError("Incomplete paired records or unknown branch")
    difference = summaries["I"]["reward"] - summaries["E"]["reward"]
    return {
        "checkpoint_id": next(iter(identities)), "target": sigmoid(difference / temperature),
        "branches": summaries, "data_digest": digest(records),
        "reward_config": {"cost_weight": cost_weight, "reference_tokens": reference_tokens,
                          "temperature": temperature},
        "judge_version": next(iter(versions)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records")
    parser.add_argument("output")
    parser.add_argument("--cost-weight", type=float, required=True)
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()
    records = read_json(args.records)
    grouped = {}
    for record in records:
        grouped.setdefault(record["checkpoint_id"], []).append(record)
    labels = [make_label(group, args.cost_weight, temperature=args.temperature)
              for group in grouped.values()]
    write_json(args.output, labels)


if __name__ == "__main__":
    main()
