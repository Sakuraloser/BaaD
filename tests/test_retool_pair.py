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
    "collection": {"max_calls": 1, "seed": 3},
    "reward": {"cost_weight": 0.1, "reference_tokens": 10, "label_temperature": 0.1},
}


def response(content):
    return dict(content=content, usage=dict(prompt_tokens=3, completion_tokens=2))


class PairTests(unittest.TestCase):
    def test_independent_tracks_and_resumed_label(self):
        policy = Mock()
        policy.continue_sequence.side_effect = [
            response("Mental calculation. <answer>4</answer>"),
            response("<code>print(2 + 2)</code>"),
            response("<answer>4</answer>"),
        ]
        judge = Mock(version="test")
        judge.batch_eq.side_effect = lambda refs, answers: [judge.score(r, a) for r, a in zip(refs, answers)]
        judge.score.return_value = dict(judge=dict(correct=1), judge_version="test", judge_usage=[])
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.collect.retool.harness.execute_tool", return_value=dict(status="ok", result="4")
        ) as sandbox:
            root = Path(directory)
            checkpoint_id, label = collect_pair(QUESTION, "4", CONFIG, policy, judge, root)
            calls = policy.continue_sequence.call_args_list
            self.assertEqual([call.args[1] for call in calls[:2]], ["", ""])
            self.assertNotIn("Mental calculation", calls[2].args[1])
            self.assertEqual(calls[2].args[1], "")
            self.assertTrue(calls[2].args[0][-2]["content"].endswith("<interpreter>4</interpreter>"))
            self.assertEqual(calls[2].args[0][-1]["role"], "user")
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
            self.assertEqual(policy.continue_sequence.call_count, 3)
            self.assertEqual(sandbox.call_count, 1)

            write_json(root / "labels" / "coverage.json",
                       {"mode": "retool_pair", "questions": [QUESTION["id"]]})
            coverage = relabel({"output_dir": root})
            self.assertEqual(coverage["resolved"], 1)
            self.assertEqual(read_json(root / "labels" / "train_labels.json"), [label])

    def test_repetitions_use_route_prompts_and_average_results(self):
        config = dict(CONFIG, collection=dict(CONFIG["collection"], repetitions=2,
                      prompts={"internal": "Think alone.", "external": "Use the sandbox if helpful."}))
        policy = Mock()
        policy.continue_sequence.side_effect = [
            response("<answer>4</answer>"),
            dict(content="<answer>3</answer>", usage=dict(prompt_tokens=5, completion_tokens=3)),
            response("<answer>4</answer>"),
            response("<answer>4</answer>"),
        ]
        judge = Mock(version="test")
        judge.batch_eq.side_effect = lambda refs, answers: [judge.score(r, a) for r, a in zip(refs, answers)]
        judge.score.side_effect = lambda reference, answer: {
            "judge": {"correct": int(answer == reference)}, "judge_version": "test", "judge_usage": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            _, label = collect_pair(QUESTION, "4", config, policy, judge, Path(directory))
        calls = [call.args for call in policy.continue_sequence.call_args_list]
        self.assertEqual([call[2] for call in calls], [3, 4, 3, 4])
        self.assertTrue(all(call[1] == "" for call in calls))
        self.assertIn("Think alone.", calls[0][0][0]["content"])
        self.assertIn("Use the sandbox if helpful.", calls[2][0][0]["content"])
        self.assertEqual(label["branches"]["I"]["accuracy"], 0.5)
        self.assertEqual(label["branches"]["I"]["tokens"], 6.5)
        self.assertEqual(label["branches"]["E"]["accuracy"], 1)
        self.assertEqual(label["branches"]["E"]["count"], 2)
        self.assertLess(label["target"], 0.5)

    def test_json_templates_replace_query_in_the_model_message(self):
        config = dict(CONFIG, collection=dict(CONFIG["collection"], prompts={
            "internal": r"Think alone. {query} Give \boxed{{answer}}.",
            "external": "Use Python if helpful. {query}",
        }))
        question = dict(QUESTION, question="Compute {x} for x=4.")
        for allow_tools, expected in (
            (False, r"Think alone. Compute {x} for x=4. Give \boxed{answer}."),
            (True, "Use Python if helpful. Compute {x} for x=4."),
        ):
            policy = Mock()
            policy.continue_sequence.return_value = response("<answer>4</answer>")
            run_reasoning(question, config, policy, allow_tools, lambda _, run: run())
            self.assertEqual(policy.continue_sequence.call_args.args[0],
                             [{"role": "user", "content": expected}])

    def test_generated_code_cannot_run_on_the_internal_track(self):
        policy = Mock()
        policy.continue_sequence.return_value = response("<code>print(4)</code>")
        with patch("src.collect.retool.harness.execute_tool") as sandbox:
            result = run_reasoning(QUESTION, CONFIG, policy, False, lambda _, run: run())
        sandbox.assert_not_called()
        self.assertEqual(result["termination"], "invalid_response")

    def test_uncertain_track_leaves_label_pending(self):
        policy = Mock()
        policy.continue_sequence.side_effect = [response("<answer>4</answer>"), response("")]
        judge = Mock(version="test")
        judge.batch_eq.side_effect = lambda refs, answers: [judge.score(r, a) for r, a in zip(refs, answers)]
        judge.score.return_value = dict(judge=dict(correct=1), judge_version="test", judge_usage=[])
        with tempfile.TemporaryDirectory() as directory:
            _, label = collect_pair(QUESTION, "4", CONFIG, policy, judge, Path(directory))
        self.assertIsNone(label)
        judge.score.assert_called_once()
