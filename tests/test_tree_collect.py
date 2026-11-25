import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.collect import build_tree, summarize, INTERNAL


class Policy:
    request = '{"subtask":"add","capability":"arithmetic","tool_name":"math_calc","arguments":{"expression":"1+1","operation":"calculate"}}'

    def complete(self, messages, seed):
        prompt = messages[-1]["content"]
        if prompt == INTERNAL:
            answer = "2"
        elif len(messages) == 3:
            answer = self.request
        else:
            answer = '{"answer":"2"}'
        return dict(content=answer, usage=dict(prompt_tokens=7, completion_tokens=3))


class Judge:
    def score(self, question, reference, answer):
        return dict(judge=dict(correct=int(answer == reference)), judge_version="test")


class TreeTest(unittest.TestCase):
    def test_edge_costs_labels_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = dict(output_dir=tmp, collection=dict(max_calls=2, seed=0),
                          tools=dict(backend="math_calc"))
            question = dict(question="1+1?", id="q", split="train")
            args = (question, "2", config, Policy(), Judge(), Path(tmp) / "cache")
            with patch("src.harness.execute_tool", return_value=dict(status="ok", tool="math_calc",
                                                                     result="2")) as tool:
                tree = build_tree(*args)
                self.assertEqual(build_tree(*args), tree)
                tool.assert_called_once()
            paths, labels, pending = summarize(tree, question, dict(cost_weight=.02,
                                                   reference_tokens=5000, label_temperature=.1))
            self.assertEqual([p["tokens"] for p in paths], [30, 20])
            self.assertEqual(paths[0]["delta_base"], 0)
            self.assertEqual(labels[0]["branches"]["I"]["tokens"], 20)
            self.assertLess(labels[0]["target"], .5)
            self.assertFalse(pending)

    def test_retrieval_request_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = dict(output_dir=tmp, collection=dict(max_calls=1, seed=0,
                          enabled_dimensions=["fact_retrieval"]), tools={})
            question = dict(question="Find the value", id="q", split="train")
            policy = Policy()
            policy.request = '{"subtask":"look up","capability":"fact_retrieval","tool_name":"search","arguments":{"queries":["value"]}}'
            with patch("src.harness.execute_tool", return_value=dict(status="ok", tool="search",
                                                                     result="2")) as tool:
                tree = build_tree(question, "2", config, policy, Judge(), Path(tmp) / "cache")
                tool.assert_called_once_with("search", {"queries": ["value"]}, config)
                self.assertEqual(set(tree["children"]), {"I", "E"})

    def test_continuation_modes(self):
        def leaf(y, tokens):
            return dict(edge_tokens=tokens, judge=dict(correct=y))

        child = dict(checkpoint_id="child", edge_tokens=10,
                     children={"I": leaf(1, 20), "E": leaf(0, 100)})
        tree = dict(checkpoint_id="root", edge_tokens=5,
                    children={"I": child, "E": leaf(1, 55)})
        args = (tree, dict(split="train"), dict(cost_weight=.02, reference_tokens=5000,
                                                label_temperature=.1))
        paths, weighted, _ = summarize(*args, "weighted")
        internal_paths, internal, _ = summarize(*args, "internal")
        self.assertEqual(paths, internal_paths)
        self.assertEqual(weighted[-1]["branches"]["I"]["tokens"], 70)
        self.assertEqual(internal[-1]["branches"]["I"]["tokens"], 30)
        self.assertLess(weighted[-1]["target"], .5)
        self.assertGreater(internal[-1]["target"], .5)
        child["children"]["E"]["judge"]["correct"] = None
        self.assertEqual(summarize(*args, "internal")[2], ["child"])
        self.assertEqual(summarize(*args, "weighted")[2], ["child", "root"])
