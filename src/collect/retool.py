"""Collect math trajectories using the Youtu chat and tool protocol."""
import json
from urllib.error import URLError

from . import harness
from .data import _math_answer
from .judge import load_prompts

PAIR_PROTOCOL = "youtu-code-interpreter-final-v4"
TOOL = {"type": "function", "function": {
    "name": "code_interpreter", "description": "A tool for executing Python code.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                   "required": ["code"]},
}}


def question_messages(question, config):
    settings = config["collection"]
    prompts = settings.get("prompts") or load_prompts(settings.get("prompt_file"))
    query = harness._question_messages(question, config)[-1]["content"]
    return [{"role": "system", "content": prompts["system"]},
            {"role": "user", "content": prompts["user"].format(query=query)}]


def turn_budget(settings):
    turns = settings.get("max_turns", 8)
    if type(turns) is not int or turns < 1:
        raise ValueError("max_turns must be a positive integer")
    return turns


def run_reasoning(question, config, policy, allow_tools, cached, seed=None):
    settings = config["collection"]
    messages = question_messages(question, config)
    seed = settings["seed"] if seed is None else seed
    route = "external" if allow_tools else "internal"
    max_turns = turn_budget(settings)
    tools = [TOOL] if allow_tools else None
    usage = dict(prompt_tokens=0, completion_tokens=0)
    generations, observations = [], []
    answer = ""
    for step in range(max_turns + 1):
        if step == max_turns:
            tools = None
            messages.append({"role": "user", "content": (
                r"This is the final answer turn. No tools are available. Do not request or simulate a tool call, write code, or attempt further verification. Use the question and the results already provided. Output only your final answer in the form \boxed{...}."
            )})
        for attempt in range(2):
            try:
                reply = cached(f"generate_{step}", lambda: policy.complete(
                    list(messages), seed, tools=tools))
                break
            except (TimeoutError, URLError) as exc:
                if isinstance(exc, URLError) and not isinstance(exc.reason, TimeoutError):
                    raise
                print(f"[generation timeout] question={question['id']} route={route} "
                      f"step={step} attempt={attempt + 1}/2", flush=True)
        else:
            termination = "generation_timeout"
            break
        harness._accumulate_usage(usage, reply["usage"])
        generations.append(reply)
        calls = reply.get("tool_calls") or []
        message = {"role": "assistant", "content": reply.get("content") or ""}
        if calls:
            message["tool_calls"] = calls
        messages.append(message)
        if reply.get("finish_reason") in ("length", "context_exhausted"):
            termination = reply["finish_reason"]
            break
        if not calls:
            text = message["content"]
            start = text.rfind(r"\boxed{")
            box = text[start:] if start >= 0 else ""
            value = _math_answer(box)
            if box and value != box:
                answer = value
            termination = "answered" if answer else "invalid_response"
            break
        if not tools:
            termination = "invalid_tool_call"
            break
        for i, call in enumerate(calls):
            try:
                fn = call["function"]
                args = json.loads(fn["arguments"])
                code = args["code"]
                if fn["name"] != "code_interpreter" or not call["id"] or not isinstance(code, str) or not code.strip():
                    raise ValueError("Invalid code_interpreter call")
            except (KeyError, TypeError, ValueError):
                termination = "invalid_tool_call"
                break
            def execute():
                obs = harness.execute_tool("pybox", {"code": code}, config)
                if obs["status"] == "infrastructure":
                    raise RuntimeError(obs["error"])
                return obs
            obs = cached(f"execute_{step}_{i}", execute)
            observations.append(obs)
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": str(obs["result"] if obs["status"] == "ok" else obs["error"])})
        else:
            continue
        break
    return dict(answer=answer, termination=termination, usage=usage, generations=generations,
                observations=observations, messages=messages)
