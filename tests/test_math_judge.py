import unittest
from unittest.mock import patch

from math_verify.errors import TimeoutException
from src.collect.math_judge import MathJudge


class MathJudgeTests(unittest.TestCase):
    def test_batch_preserves_order_and_uncertainty(self):
        judge = MathJudge()
        results = judge.batch_eq(
            ["28", r"\frac{1}{2}", "10", "9", r"\sqrt{13}"],
            [r"The answer is \boxed{28}.", "0.5", "9", "不会", "D"],
        )
        self.assertEqual([row["judge"]["correct"] for row in results], [1, 1, 0, 0, None])
        with self.assertRaises(ValueError):
            judge.batch_eq(["1"], [])

    def test_normalized_comparison_before_symbolic_parsing(self):
        judge = MathJudge()
        with patch("src.collect.math_judge._parse_math", side_effect=AssertionError):
            for gold, answer in [(r"\text{B}", "B"), (r"\(\dfrac{1}{2}\)", r"$\frac{1}{2}$"),
                                 (r"\left(-2,1\right)", "(−2,1)")]:
                self.assertEqual(judge.score(gold, answer)["judge"]["correct"], 1)
            self.assertEqual(judge.score(r"\text{B,E}", "B")["judge"]["correct"], 0)
            self.assertIsNone(judge.score("9", "C")["judge"]["correct"])

    def test_comparison_timeout_is_pending(self):
        with patch("src.collect.math_judge.verify", side_effect=TimeoutException("timeout")):
            result = MathJudge().score("0.25", r"\frac{1}{4}")
        self.assertIsNone(result["judge"]["correct"])
