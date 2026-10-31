# -*- coding: utf-8 -*-
"""agent 循环：双轨求解（τ_in 纯内化 / τ_out Harness 辅助）。异步版。

prompt 四层分离：
  角色层   —— 通用，两轨共用
  推理层   —— 按 τ_in/τ_out 分流（CoT vs 检索-推理）
  工具层   —— 交给 function calling 的 tools 参数 + 工具 description，不写死在 prompt
  输出层   —— 引导 JSON 输出，scorer 优先解析 JSON（兜底旧格式）
"""
import json
import time

from tool_loader import ToolSet


# 角色层（通用）
_SYSTEM_PROMPT_BASE = (
    "You are a helpful assistant that answers questions accurately and concisely."
)

# 推理层（按轨道分流）
_SYSTEM_PROMPT_IN = _SYSTEM_PROMPT_BASE + (
    "\n\nYou have no tools. Think step by step, reason from your own internal "
    "knowledge, weigh conflicting possibilities, and give the best-supported answer."
    "\n\nEnd your response with a single JSON object in this exact format:\n"
    '{"answer": "<final answer>"}'
)

_SYSTEM_PROMPT_OUT = _SYSTEM_PROMPT_BASE + (
    "\n\nUse the available tools when needed. Reason only from retrieved evidence, "
    "not from memory. If evidence is missing or conflicting, keep searching rather "
    "than guessing.\n"
    "\nEnd your response with a single JSON object in this exact format:\n"
    '{"answer": "<final answer>"}'
)


async def solve(client, model, toolset: ToolSet, question, use_harness, max_turns=6, thinking=False) -> dict:
    """跑一条轨迹。use_harness 直接传入 _solve。"""
    return await _solve(client, model, toolset, question, use_harness,
                        max_turns=max_turns, thinking=thinking)


async def _solve(client, model, toolset: ToolSet, question, use_harness, max_turns, thinking) -> dict:
    system = _SYSTEM_PROMPT_IN if not use_harness else _SYSTEM_PROMPT_OUT
    messages = [
        {"role": "system", "content": system},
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
            model=model, messages=messages, temperature=0.0,
            max_tokens=1024, extra_body=extra,
        )
        usage = getattr(resp, "usage", None)
        prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        answer = resp.choices[0].message.content or ""
    else:
        for _ in range(max_turns):
            resp = await client.chat.completions.create(
                model=model, messages=messages, tools=toolset.openai,
                tool_choice="auto", temperature=0.0,
                max_tokens=1024, extra_body=extra,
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
