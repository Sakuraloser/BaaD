"""Regression coverage for independent full-question trajectories."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.collect.collect import collect_pair, relabel
from src.collect.retool import run_reasoning
from src.collect.snapshot import Snapshot
from src.collect.storage import digest, read_json, write_json


QUESTION = {"id": "q", "split": "train", "question": "What is 2 + 2?"}
CONFIG = {
    "model": {}, "policy": {}, "tools": {"backend": "pybox"},
    "collection": {"max_turns": 2, "seed": 3},
    "reward": {"cost_weight": 0.1, "reference_tokens": 10, "label_temperature": 0.1},
}


def response(content):
    return dict(content=content, usage=dict(prompt_tokens=3, completion_tokens=2))


class PairTests(unittest.TestCase):
    def test_independent_tracks_and_resumed_label(self):
        policy = Mock()
        policy.complete.side_effect = [
            response("Mental calculation. \\boxed{4}"),
            dict(response(""), tool_calls=[{"id":"c1","type":"function","function":{"name":"code_interpreter","arguments":'{"code":"print(2 + 2)"}'}}]),
            response("\\boxed{4}"),
        ]
        judge = Mock(version="test")
        judge.batch_eq.side_effect = lambda refs, answers: [judge.score(r, a) for r, a in zip(refs, answers)]
        judge.score.return_value = dict(judge=dict(correct=1), judge_version="test", judge_usage=[])
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.collect.retool.harness.execute_tool", return_value=dict(status="ok", result="4")
        ) as sandbox:
            root = Path(directory)
            checkpoint_id, label = collect_pair(QUESTION, "4", CONFIG, policy, judge, root)
            calls = policy.complete.call_args_list
            self.assertIsNone(calls[0].kwargs["tools"])
            self.assertEqual(calls[1].kwargs["tools"][0]["function"]["name"], "code_interpreter")
            self.assertEqual(calls[2].args[0][-1], {"role":"tool","tool_call_id":"c1","content":"4"})
            self.assertTrue(calls[2].kwargs["tools"])
            sandbox.assert_called_once_with("pybox", {"code": "print(2 + 2)"}, CONFIG)
            self.assertGreater(label["target"], 0.5)
            self.assertEqual(label["branches"]["I"]["tokens"], 5)
            self.assertEqual(label["branches"]["E"]["tokens"], 10)
            snapshot = Snapshot.load(root / "snapshots" / f"{checkpoint_id}.json")
            self.assertEqual(len(snapshot.messages), 2)
            record = read_json(root / "pairs" / f"{digest('q')}.json")
            self.assertAlmostEqual(record["paths"][1]["delta_base"], -0.05)

            self.assertEqual(collect_pair(QUESTION, "4", CONFIG, policy, judge, root),
                             (checkpoint_id, label))
            self.assertEqual(policy.complete.call_count, 3)
            self.assertEqual(sandbox.call_count, 1)

            write_json(root / "labels" / "coverage.json",
                       {"mode": "retool_pair", "questions": [QUESTION["id"]]})
            coverage = relabel({"output_dir": root})
            self.assertEqual(coverage["resolved"], 1)
            self.assertEqual(read_json(root / "labels" / "train_labels.json"), [label])

    def test_repetitions_use_route_prompts_and_average_results(self):
        config = dict(CONFIG, collection=dict(CONFIG["collection"], repetitions=2,
                      prompts={"system": "Test system.", "user": "{query}"}))
        policy = Mock()
        policy.complete.side_effect = [
            response("\\boxed{4}"),
            dict(content="\\boxed{3}", usage=dict(prompt_tokens=5, completion_tokens=3)),
            response("\\boxed{4}"),
            response("\\boxed{4}"),
        ]
        judge = Mock(version="test")
        judge.batch_eq.side_effect = lambda refs, answers: [judge.score(r, a) for r, a in zip(refs, answers)]
        judge.score.side_effect = lambda reference, answer: {
            "judge": {"correct": int(answer == reference)}, "judge_version": "test", "judge_usage": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            _, label = collect_pair(QUESTION, "4", config, policy, judge, Path(directory))
        calls = [call.args for call in policy.complete.call_args_list]
        self.assertEqual([call[1] for call in calls], [3, 4, 3, 4])
        self.assertEqual(calls[0][0], calls[2][0])
        self.assertEqual(label["branches"]["I"]["accuracy"], 0.5)
        self.assertEqual(label["branches"]["I"]["tokens"], 6.5)
        self.assertEqual(label["branches"]["E"]["accuracy"], 1)
        self.assertEqual(label["branches"]["E"]["count"], 2)
        self.assertLess(label["target"], 0.5)

    def test_json_templates_replace_query_in_the_model_message(self):
        config = dict(CONFIG, collection=dict(CONFIG["collection"], prompts={
            "system": "Test system.", "user": r"{query} Give \boxed{{answer}}.",
        }))
        question = dict(QUESTION, question="Compute {x} for x=4.")
        policy = Mock()
        policy.complete.return_value = response(r"Result: \boxed{\frac{1}{2}}")
        result = run_reasoning(question, config, policy, False, lambda _, run: run())
        self.assertEqual(result["answer"], r"\frac{1}{2}")
        self.assertEqual(policy.complete.call_args.args[0][-1]["content"],
                         r"Compute {x} for x=4. Give \boxed{answer}.")

    def test_multiple_calls_count_as_one_turn(self):
        calls = [{"id": str(i), "function": {"name": "code_interpreter",
                  "arguments": '{"code":"print(4)"}'}} for i in range(2)]
        policy = Mock()
        tool_reply = dict(response(""), tool_calls=calls)
        policy.complete.side_effect = [tool_reply] * 8 + [response(r"\boxed{4}")]
        with patch("src.collect.retool.harness.execute_tool", return_value={"status":"ok","result":"4"}):
            config = dict(CONFIG, collection=dict(CONFIG["collection"], max_turns=8))
            result = run_reasoning(QUESTION, config, policy, True, lambda _, run: run())
        self.assertEqual(result["termination"], "answered")
        self.assertEqual(result["answer"], "4")
        self.assertEqual(len(result["generations"]), 9)
        self.assertEqual(len(result["observations"]), 16)
        final = policy.complete.call_args
        self.assertIsNone(final.kwargs["tools"])
        self.assertEqual(final.args[0][-2]["role"], "tool")
        self.assertEqual(final.args[0][-1]["role"], "user")
        self.assertIn("Do not request or simulate a tool call", final.args[0][-1]["content"])

    def test_generated_code_cannot_run_on_the_internal_track(self):
        policy = Mock()
        policy.complete.return_value = dict(response(""), tool_calls=[{"id":"c1","type":"function","function":{"name":"code_interpreter","arguments":'{"code":"print(2 + 2)"}'}}])
        with patch("src.collect.retool.harness.execute_tool") as sandbox:
            result = run_reasoning(QUESTION, CONFIG, policy, False, lambda _, run: run())
        sandbox.assert_not_called()
        self.assertEqual(result["termination"], "invalid_tool_call")

    def test_uncertain_track_leaves_label_pending(self):
        policy = Mock()
        policy.complete.side_effect = [response("\\boxed{4}"), response("")]
        judge = Mock(version="test")
        judge.batch_eq.side_effect = lambda refs, answers: [judge.score(r, a) for r, a in zip(refs, answers)]
        judge.score.return_value = dict(judge=dict(correct=1), judge_version="test", judge_usage=[])
        with tempfile.TemporaryDirectory() as directory:
            _, label = collect_pair(QUESTION, "4", CONFIG, policy, judge, Path(directory))
        self.assertIsNone(label)
        judge.score.assert_called_once()
