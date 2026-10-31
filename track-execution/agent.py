# -*- coding: utf-8 -*-
"""agent 循环：双轨求解（τ_in 纯内化 / τ_out Harness 辅助）。异步版。"""
import json
import time

from tool_loader import ToolSet


_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions accurately.\n"
    "Instructions:\n"
    "1. If you need information, call the search tool with a short keyword query.\n"
    "2. After searching, briefly write your reasoning and cite the key evidence you found.\n"
    "3. Always end your response with a single line in the exact format: Answer: <final answer>\n"
    "The <final answer> is just the answer itself (a word, short phrase, or yes/no), with no extra text after it."
)


async def solve(client, model, toolset: ToolSet, question, use_harness, max_turns=6, thinking=False) -> dict:
    """跑一条轨迹。use_harness 直接传入 _solve。"""
    return await _solve(client, model, toolset, question, use_harness,
                        max_turns=max_turns, thinking=thinking)


async def _solve(client, model, toolset: ToolSet, question, use_harness, max_turns, thinking) -> dict:
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    extra = {"chat_template_kwargs": {"enable_thinking": thinking}}

    n_tool_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    t0 = time.perf_counter()
    answer = ""

    if not use_harness:
        resp = await client.chat.completions.create(
            model=model, messages=messages, temperature=0.0, extra_body=extra,
        )
        usage = getattr(resp, "usage", None)
        prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        answer = resp.choices[0].message.content or ""
    else:
        for _ in range(max_turns):
            resp = await client.chat.completions.create(
                model=model, messages=messages, tools=toolset.openai, tool_choice="auto",
                temperature=0.0, extra_body=extra,
            )
            usage = getattr(resp, "usage", None)
            prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens += getattr(usage, "completion_tokens", 0) or 0
            msg = resp.choices[0].message

            if getattr(msg, "tool_calls", None):
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
                })
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    try:
                        fn_args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        fn_args = {}
                    result = await toolset.invoke(fn_name, fn_args)
                    n_tool_calls += 1
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
            else:
                answer = msg.content or ""
                break

    latency_s = round(time.perf_counter() - t0, 2)
    return {
        "use_harness": use_harness,
        "answer": answer,
        "n_tool_calls": n_tool_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_s": latency_s,
    }
