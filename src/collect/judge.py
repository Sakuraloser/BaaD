import json
import os
import re
from pathlib import Path

from .data import _math_answer
from .storage import digest, read_json, write_json


def load_prompts(prompt_file=None):
    path = Path(__file__).resolve().parents[2] / (prompt_file or "configs/prompt.json")
    prompts = read_json(path)
    if not isinstance(prompts, dict) or not isinstance(prompts.get("judge"), str) or not prompts["judge"].strip():
        raise ValueError(f"{path} requires a nonempty judge prompt")
    return prompts


def _final_answer(value):
    """Unwrap a standalone answer tag or LaTeX answer box."""
    value = value.strip()
    tagged = re.fullmatch(r"<answer>(.*?)</answer>", value, flags=re.S)
    if tagged:
        value = tagged[1].strip()
    boxed = re.fullmatch(r"\\boxed\s*\{(.*)\}", value, flags=re.S)
    if boxed:
        extracted = _math_answer(value)
        if extracted == boxed[1].strip():
            return extracted
    return value


def parse_judgment(text):
    if isinstance(text, str) and "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    result = json.loads(text)
    if not isinstance(result, dict) or not isinstance(result.get("reason"), str):
        raise ValueError("Invalid judge response")
    if result.get("status") == "ok":
        if type(result.get("correct")) is not int or result["correct"] not in (0, 1):
            raise ValueError("Invalid correctness")
    elif result.get("status") != "uncertain" or result.get("correct") is not None:
        raise ValueError("Invalid judge status")
    return {key: result[key] for key in ("status", "correct", "reason")}


class Judge:
    def __init__(self, client, cache_directory, attempts=3, prompt=None):
        self.client = client
        self.cache_directory = Path(cache_directory)
        self.attempts = attempts
        self.prompt = load_prompts()["judge"] if prompt is None else prompt
        self.version = digest({"client": client.identity, "prompt": self.prompt})

    def score(self, reference, candidate):
        reference = _final_answer(reference)
        candidate = _final_answer(candidate)
        inputs = {"reference_answer": reference, "candidate_answer": candidate}
        path = self.cache_directory / (digest([self.version, inputs]) + ".json")
        if path.exists():
            return read_json(path)
        if not candidate.strip():
            result = {"status": "ok", "correct": 0, "reason": "Empty answer"}
            usage = []
        elif candidate == reference:
            result = {"status": "ok", "correct": 1, "reason": "Final answers match"}
            usage = []
        else:
            usage = []
            for attempt in range(self.attempts):
                response = self.client.complete([
                    {"role": "system", "content": self.prompt},
                    {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
                ], seed=attempt)
                usage.append(response["usage"])
                try:
                    result = parse_judgment(response["content"])
                    break
                except (ValueError, TypeError, KeyError) as error:
                    directory = Path(__file__).resolve().parents[1] / "log"
                    directory.mkdir(exist_ok=True)
                    job = os.environ.get("SLURM_JOB_ID") or str(os.getpid())
                    diagnostic = dict(inputs, attempt=attempt + 1, cache_key=path.stem,
                                      content=response.get("content"), usage=response["usage"],
                                      finish_reason=response.get("finish_reason"),
                                      error=f"{type(error).__name__}: {error}")
                    with (directory / f"judge_failures_{job}.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps(diagnostic, ensure_ascii=False) + "\n")
                    if attempt + 1 == self.attempts:
                        result = {"status": "uncertain", "correct": None,
                                  "reason": "Judge response could not be parsed"}
        record = {"judge": result, "judge_version": self.version, "judge_usage": usage}
        write_json(path, record)
        return record
