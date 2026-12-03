"""Regression tests for boundary training and controlled execution."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.collect import collect, harness
from src.collect.snapshot import Snapshot
from src.collect.storage import digest, read_json, write_json


def snapshot(remaining=3):
    return Snapshot("q", "train", [{"role": "user", "content": "Question"}],
                    "fact_retrieval", "Find a fact", "search", {"queries": ["fact"]},
                    remaining, {}, original_decision="I")


class Client:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def complete(self, messages, seed):
        return {"content": next(self.outputs),
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


class ExecutionTests(unittest.TestCase):
    def test_internal_denies_both_retrieval_tools(self):
        client = Client(['{"tool":"fetch","arguments":{"title":"x"}}', "Fact",
                         '{"answer":"done"}'])
        with patch.object(harness, "execute_tool") as tool:
            result = harness.run_branch(snapshot(), "I", 1, client, {})
        tool.assert_not_called()
        self.assertEqual(result["final_answer"], "done")
        self.assertEqual(result["usage"]["prompt_tokens"], 30)

    def test_zero_budget_cannot_call_external_tool(self):
        with patch.object(harness, "execute_tool") as tool:
            result = harness.run_branch(snapshot(0), "E", 0, Client([]), {})
        tool.assert_not_called()
        self.assertEqual(result["termination"], "budget_exhausted")

    def test_timeout_is_scored_failure(self):
        with patch.object(harness, "_call_tool", side_effect=TimeoutError("timeout")):
            result = harness.execute_tool("search", {}, {"tools": {"max_attempts": 2}})
        self.assertEqual(result["status"], "failure")
        self.assertEqual(len(result["attempts"]), 2)

    def test_every_deployment_node_is_routed(self):
        proposal = {"snapshot": snapshot(), "proposal": {},
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        final = {"snapshot": None, "proposal": {"answer": "done"}, "usage": {}}
        outcome = {"termination": "subtask_completed", "messages": snapshot().messages,
                   "usage": {"tool_calls": 1}, "events": [], "final_answer": None}
        decisions = []
        def route(state, config):
            decisions.append(state)
            return "I"
        with patch.object(harness, "_policy_client"), patch.object(
            harness, "propose_checkpoint", side_effect=[proposal, proposal, final]), patch.object(
            harness, "run_branch", return_value=outcome) as branch:
            result = harness.run_question({"id": "q", "question": "Question"}, route, {})
        self.assertEqual(len(decisions), 2)
        self.assertTrue(all(not call.kwargs["continue_to_answer"] for call in branch.call_args_list))
        self.assertEqual(result["termination"], "completed")

    def test_unsupported_collection_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Only retool_pair collection"):
            collect.collect({"collection": {"mode": "paired"}})

    def test_legacy_snapshot_keeps_identity(self):
        state = snapshot().state_dict()
        state.pop("original_decision")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            write_json(path, {"state": state, "checkpoint_id": digest(state)})
            loaded = Snapshot.load(path)
            self.assertEqual(loaded.checkpoint_id, digest(state))


try:
    import torch
    from src.train import train, boundary
    from src.eval import eval as evaluation
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainingTests(unittest.TestCase):
    def dataset(self):
        return {"x": torch.tensor([[1.0], [-1.0]]), "dims": torch.tensor([1, 1]),
                "targets": torch.tensor([0.9, 0.1]), "internal": torch.tensor([1., 0.]),
                "external": torch.tensor([0., 1.]), "count": 2}

    def test_split_filter(self):
        features = {"dim": 1, "rows": [
            {"checkpoint_id": name, "question_id": name, "dimension": "fact_retrieval",
             "split": split, "feature": [1.]} for name, split in [("a", "train"), ("b", "validation")]]}
        labels = [{"checkpoint_id": name, "target": 0.5,
                   "branches": {"I": {"reward": 0.}, "E": {"reward": 1.}}} for name in ("a", "b")]
        result = train._build_dataset(features, labels, {"fact_retrieval"}, "train")
        self.assertEqual(result["question_ids"], ["a"])

    def test_reward_selection_uses_utility(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {"output_dir": directory, "training": {"reward_epochs": 2,
                      "batch_size": 2, "early_stopping_patience": 3}}
            head = boundary.BoundaryHead(1)
            with patch.object(train, "_reward_validation_score", side_effect=[0.8, 0.2]):
                train._train_stage(head, self.dataset(), self.dataset(), config, "reward", {})
            best = torch.load(train._best_path(config, 2), weights_only=True)
            self.assertEqual(best["score"], 0.8)
            for name, value in head.state_dict().items():
                self.assertTrue(torch.equal(value, best["state"][name]))

    def test_original_choice_and_untrained_fallback(self):
        self.assertEqual(evaluation.original_policy(snapshot(), {}), "I")
        policy = evaluation.make_learned_policy(None, None, {})
        self.assertIsNone(policy(snapshot(), {"collection": {"enabled_dimensions": []}}))

    def test_completed_answers_are_not_failures(self):
        class Judge:
            def score(self, *args):
                return {"judge": {"status": "ok", "correct": 1}, "judge_usage": []}
        outcome = {"final_answer": "yes", "termination": "completed", "usage": {}, "events": []}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            evaluation, "_private_references", return_value={"q": {"answer": "yes"}}), patch.object(
            harness, "run_question", return_value=outcome):
            report = evaluation.evaluate_live([{"id": "q", "question": "Q"}],
                                               {"internal": None}, Judge(), {"output_dir": directory})
        self.assertEqual(report["aggregates"]["internal"]["failures"], 0)

    def test_interrupted_stage_matches_continuous_training(self):
        from src.train import checkpoint
        with tempfile.TemporaryDirectory() as directory:
            config = {"output_dir": directory, "training": {"supervised_epochs": 3,
                      "batch_size": 1, "early_stopping_patience": 5}}
            torch.manual_seed(42)
            initial = boundary.BoundaryHead(1)
            expected = copy.deepcopy(initial)
            train._train_stage(expected, self.dataset(), self.dataset(), config, "supervised", {})
            config["output_dir"] = str(Path(directory) / "resumed")
            interrupted = copy.deepcopy(initial)
            save = train._save_state
            def stop_after_save(*args, **kwargs):
                save(*args, **kwargs)
                if args[6] == 1:
                    raise InterruptedError("Simulated interruption")
            with patch.object(train, "_save_state", side_effect=stop_after_save):
                with self.assertRaises(InterruptedError):
                    train._train_stage(interrupted, self.dataset(), self.dataset(), config, "supervised", {})
            state = checkpoint.restore_training_state(train._state_path(config), {})
            interrupted.load_state_dict(state["head_state"])
            checkpoint.restore_rng_states(state["rng_states"])
            train._train_stage(interrupted, self.dataset(), self.dataset(), config, "supervised", {}, state)
            for name, value in expected.state_dict().items():
                self.assertTrue(torch.equal(value, interrupted.state_dict()[name]))

    def test_reward_resume_preserves_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            features = {"dim": 1, "feature_version": "v", "rows": [
                {"checkpoint_id": name, "question_id": name, "dimension": "fact_retrieval",
                 "split": split, "feature": [1.]} for name, split in [("a", "train"), ("b", "validation")]]}
            rewards = {"cost_weight": 0.1, "reference_tokens": 1000, "temperature": 0.1}
            labels = [{"checkpoint_id": name, "target": 0.5, "judge_version": "j",
                       "reward_config": rewards, "branches": {"I": {"reward": 0.}, "E": {"reward": 1.}}}
                      for name in ("a", "b")]
            config = {"output_dir": directory, "reward": {"cost_weight": 0.1},
                      "training": {"reward_selection": "fixed_state"}}
            write_json(Path(directory) / "features/features.json", features)
            write_json(Path(directory) / "labels/labels.json", labels)
            def restore(config, head, metadata):
                with torch.no_grad():
                    head.projection.weight.fill_(7.)
                return {"phase": "reward"}
            def stage(head, *args):
                self.assertTrue(torch.all(head.projection.weight == 7.))
                return head, None, None, {}
            with patch.object(train, "_restore_if_requested", side_effect=restore), patch.object(
                train, "_reload_best_stage_one") as reload, patch.object(train, "_train_stage", side_effect=stage):
                train.train(config)
            # The only reload evaluates the retained candidate after stage two.
            self.assertEqual(reload.call_count, 1)


if __name__ == "__main__":
    unittest.main()
