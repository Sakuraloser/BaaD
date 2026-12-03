"""Local pairwise mathematical equivalence checks for the ReTool task."""
import re
from functools import lru_cache
from importlib.metadata import version

from math_verify import LatexExtractionConfig, parse, verify
from math_verify.errors import TimeoutException

from .data import _math_answer


def _answer(text):
    text = text.strip()
    tagged = re.fullmatch(r"<answer>(.*?)</answer>", text, re.S)
    if tagged:
        text = tagged[1].strip()
    return _math_answer(text).strip()


def _normalized(text):
    """Remove presentation markup while preserving signs, grouping and units."""
    while text:
        for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
            if len(text) > len(left) + len(right) and text.startswith(left) and text.endswith(right):
                text = text[len(left):-len(right)].strip()
                break
        else:
            wrapped = re.fullmatch(r"\\(?:text|textrm|mathrm)\s*\{([^{}]*)\}", text)
            if not wrapped:
                break
            text = wrapped[1].strip()
    text = text.replace("−", "-")
    text = re.sub(r"\\[dt]frac(?![A-Za-z])", lambda _: r"\frac", text)
    text = re.sub(r"\\(?:left|right)(?=[()[\]|])", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if re.fullmatch(r"[A-E](?:\s*,\s*[A-E])*", text):
        text = text.replace(" ", "")
    return text


@lru_cache(maxsize=2048)
def _parse_math(text):
    if not text or "$" in text or re.search(r"\b[A-Za-z]{3,}\s+[A-Za-z]{3,}\b", text):
        return []
    return parse("$" + text + "$", extraction_config=[LatexExtractionConfig()],
                 fallback_mode="no_fallback", parsing_timeout=3)


class MathJudge:
    version = "math-equivalence-v3/" + version("math-verify")

    def score(self, reference, candidate):
        gold, answer = _normalized(_answer(reference)), _normalized(_answer(candidate))
        if not gold:
            correct, reason = None, "Missing reference"
        elif not answer or answer.casefold() in {"i don't know", "不会"}:
            correct, reason = 0, "No answer"
        elif gold == answer:
            correct, reason = 1, "Normalized answer match"
        elif all(re.fullmatch(r"[A-E](?:,[A-E])*", value) for value in (gold, answer)):
            correct = int(set(gold.split(",")) == set(answer.split(",")))
            reason = "Option set comparison"
        elif re.fullmatch(r"[A-E]", answer) and not re.fullmatch(r"[A-E]", gold):
            correct, reason = None, "Option mapping required"
        else:
            left, right = _parse_math(gold), _parse_math(answer)
            if left and right:
                try:
                    correct = int(verify(left, right, timeout_seconds=5, raise_on_error=True))
                    reason = "Equivalent" if correct else "Mathematical mismatch"
                except TimeoutException:
                    correct, reason = None, "Comparison timed out"
                except Exception as error:
                    correct, reason = None, f"Unsupported comparison: {type(error).__name__}"
            else:
                correct, reason = None, "Unsupported answer format"
        return dict(judge=dict(status="uncertain" if correct is None else "ok",
                               correct=correct, reason=reason),
                    judge_version=self.version, judge_usage=[])

    def batch_eq(self, references, candidates):
        """Return one judgment per aligned pair, in input order."""
        if len(references) != len(candidates):
            raise ValueError("Reference and candidate counts differ")
        return [self.score(ref, answer) for ref, answer in zip(references, candidates)]
