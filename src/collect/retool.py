"""Run a full-question ReTool reasoning trajectory."""

import html
import re
from urllib.error import URLError

from . import harness

CONTROL = re.compile(r"</?(?:intern|extern|subtask|answer|interpreter|code)>")

PAIR_PROTOCOL = "retool-question-pair-v1"
ANSWER_PROMPT = "Solve the problem. End with one <answer>\\boxed{result}</answer> block. If you cannot solve it, return exactly <answer>\\boxed{I don't know}</answer>."
INTERNAL_PROMPT = "Reason independently without tools or Python execution."
EXTERNAL_PROMPT = (
    "You now have the ability to selectively write executable Python code to enhance your reasoning process. "
    "The Python code will be executed by an external sandbox, and the output (wrapped in `<interpreter>output_str</interpreter>`) can be returned to aid your reasoning and help you arrive at the final answer. "
    "The Python code should be complete scripts, including necessary imports.\n"
    "Each code snippet is wrapped with `<code>\n```python\ncode snippet\n```\n</code>`.\n"
    "Only the sandbox writes <interpreter>...</interpreter>."
)
PAIR_EVENT = re.compile(r"<(answer|code)>(.*?)</\1>\s*$", re.S)


def tool_budget(settings):
    return settings.get("retool_max_calls", settings.get("max_calls", 8))


def run_reasoning(question, config, policy, allow_tools, cached, seed=None):
    """Run one complete trajectory with an independent transcript and tool budget."""
    settings = config["collection"]
    messages = harness._question_messages(question, config)
    if seed is None:
        seed = settings["seed"]
    route = "external" if allow_tools else "internal"
    default = EXTERNAL_PROMPT if allow_tools else INTERNAL_PROMPT
    instructions = settings.get("prompts", {}).get(route, default)
    if "{query}" in instructions:
        messages = [{"role": "user", "content": instructions.format(query=messages[-1]["content"])}]
    else:
        messages[0]["content"] = f"{ANSWER_PROMPT} {instructions}"
    remaining = tool_budget(settings) if allow_tools else 0
    sequence = ""
    usage = dict(prompt_tokens=0, completion_tokens=0)
    generations, observations = [], []
    answer = ""

    while True:
        step = len(generations)
        final_turn = allow_tools and remaining == 0
        if final_turn:
            messages = list(messages)
            if sequence:
                messages.append({"role": "assistant", "content": sequence})
            instruction = "The Python call budget is exhausted. " + ANSWER_PROMPT
            if messages[-1]["role"] == "user":
                messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n\n" + instruction}
            else:
                messages.append({"role": "user", "content": instruction})
            sequence = ""
        stops = ["</answer>"] + (["</code>"] if allow_tools and remaining != 0 else [])
        cache_key = f"final_answer_{step}" if final_turn else f"generate_{step}"
        for attempt in range(2):
            try:
                reply = cached(cache_key, lambda: policy.continue_sequence(
                    messages, sequence, seed, stops))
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
        body = reply["content"] or ""
        sequence += body
        event = PAIR_EVENT.search(body)
        if reply.get("finish_reason") == "context_exhausted":
            termination = "context_exhausted"
            break
        if not event or CONTROL.search(body[:event.start()]) or CONTROL.search(event[2]):
            termination = "invalid_response"
            break
        value = event[2].strip()
        if event[1] == "answer" and value:
            answer, termination = value, "answered"
            break
        if event[1] != "code" or remaining == 0 or not value:
            termination = "invalid_response"
            break
        code = re.sub(r"^\x60\x60\x60(?:python)?\s*|\s*\x60\x60\x60$", "", value).strip()

        def execute():
            observation = harness.execute_tool("pybox", {"code": code}, config)
            if observation["status"] == "infrastructure":
                raise RuntimeError(observation["error"])
            return observation

        observation = cached(f"execute_{step}", execute)
        observations.append(observation)
        output = observation["result"] if observation["status"] == "ok" else observation["error"]
        sequence += "<interpreter>" + html.escape(str(output)) + "</interpreter>"
        if remaining is not None:
            remaining -= 1

    return dict(answer=answer, termination=termination, usage=usage, generations=generations,
                observations=observations,
                messages=messages + [{"role": "assistant", "content": sequence}])
