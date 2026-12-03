"""Controlled execution and real retrieval calls for Boundary-as-a-Decision.

The frozen policy is a text chat model served behind an OpenAI-compatible
endpoint (:class:`client.ChatClient`). Tool use is expressed in text as a JSON
object ``{"tool": ..., "arguments": {...}}`` and the final answer as either an
``<answer>...</answer>`` tag or a JSON object with an ``"answer"`` key. Keeping
this protocol text-based means the same policy client drives checkpoint
proposals, subtask completion, continuation and evaluation.

The module distinguishes two failure classes:

* :class:`ToolFailure`            -- an ordinary, expected tool failure (bad
  arguments, no result, title mismatch) that is returned to the policy as an
  observation and whose cost still counts toward the branch reward.
* :class:`InfrastructureFailure`  -- an invalid experiment configuration or
  explicit infrastructure interruption requiring later resumption.
"""

import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .client import ChatClient
from .snapshot import DIMENSIONS, Snapshot

#: The only tool actions the harness may dispatch.
TOOLS = ("search", "fetch")

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", flags=re.DOTALL | re.IGNORECASE)

_DEFAULT_MAX_RESULT_CHARS = 1200


class InvalidProposal(ValueError):
    """The policy returned an unusable checkpoint proposal."""


class ToolFailure(Exception):
    """An ordinary tool failure that should be returned as an observation."""


class InfrastructureFailure(Exception):
    """An infrastructure interruption requiring later resumption."""


# --------------------------------------------------------------------------- #
# Tool adapter
# --------------------------------------------------------------------------- #
def _tool_config(config):
    return config.get("tools", {})


def _post_retrieval(endpoint, payload, timeout):
    request = urllib.request.Request(
        endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _parse_doc(doc):
    """Normalize the retrieval server's document shapes into title/text."""
    if not isinstance(doc, dict):
        return {"title": "", "text": str(doc)}
    if isinstance(doc.get("document"), dict):
        doc = doc["document"]
    contents = doc.get("contents")
    if contents:
        lines = str(contents).split("\n", 1)
        title = lines[0].strip().strip('"')
        text = lines[1].strip() if len(lines) > 1 else ""
    else:
        title = doc.get("title", "")
        text = doc.get("text") or doc.get("snippet") or str(doc)
    return {"title": title, "text": text}


def _truncate(text, limit):
    if len(text) <= limit:
        return text, False
    return text[:limit] + " ...", True


def _format_search_results(docs, limit):
    results, seen = [], set()
    for doc in docs:
        item = _parse_doc(doc)
        key = (item["title"], item["text"][:80])
        if key in seen or not item["title"]:
            continue
        seen.add(key)
        text, truncated = _truncate(item["text"], limit)
        results.append({"title": item["title"], "text": text, "truncated": truncated})
    return results


def _format_fetch_result(doc, requested_title):
    item = _parse_doc(doc)
    if not item["title"] or not _titles_match(item["title"], requested_title):
        raise ToolFailure(f"fetch title mismatch: requested {requested_title!r}, got {item['title']!r}")
    return {"found": True, "title": item["title"], "text": item["text"]}


def _titles_match(actual, requested):
    def normalize(value):
        return " ".join(str(value).strip().lower().split())
    return normalize(actual) == normalize(requested)


def _math_mode(config):
    return config.get("tools", {}).get("backend") == "math_calc"


def _available(config):
    backend = config.get("tools", {}).get("backend")
    return (backend,) if backend in ("math_calc", "pybox") else TOOLS


def _call_tool(name, arguments, config):
    if name == "pybox":
        from tools.pybox import PyBox
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip() or len(code.encode()) > 32768:
            raise ToolFailure("Supply a nonempty Python code string up to 32 KiB")
        try:
            with PyBox(timeout=config["tools"].get("timeout_seconds", 30)) as box:
                reply = box.execute(code)
        except (OSError, RuntimeError) as exc:
            raise InfrastructureFailure(str(exc)) from exc
        if reply["status"] != "ok":
            raise ToolFailure(reply["output"][-2000:])
        return reply["output"][:config["tools"].get("max_result_chars", 1200)]
    if name == "math_calc" and _math_mode(config):
        from tools.math_calc import run
        try:
            return run(**arguments)
        except (ValueError, TypeError) as exc:
            raise ToolFailure(str(exc)) from exc
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            raise InfrastructureFailure(str(exc)) from exc
    tools = _tool_config(config)
    endpoint = tools.get("retrieval_url")
    if not endpoint:
        raise InfrastructureFailure("tools.retrieval_url is not configured")
    timeout = float(tools.get("timeout_seconds", 30))
    limit = int(tools.get("max_result_chars", _DEFAULT_MAX_RESULT_CHARS))

    if name == "search":
        queries = arguments.get("queries")
        if not isinstance(queries, (list, tuple)) or not queries:
            raise ToolFailure("search requires a non-empty 'queries' list")
        queries = [str(query) for query in queries][:3]
        topk = int(arguments.get("max_results", 5))
        payload = {"queries": queries, "topk": topk, "return_scores": False}
        data = _post_retrieval(endpoint, payload, timeout)
        docs = data.get("result", [[]])[0]
        return _format_search_results(docs, limit)

    if name == "fetch":
        title = str(arguments.get("title", "")).strip()
        if not title:
            raise ToolFailure("fetch requires a non-empty 'title'")
        payload = {"queries": [title], "topk": 1, "return_scores": False}
        data = _post_retrieval(endpoint, payload, timeout)
        docs = data.get("result", [[]])[0]
        if not docs:
            raise ToolFailure(f"document not found: {title}")
        return _format_fetch_result(docs[0], title)

    raise ToolFailure(f"unregistered tool: {name}")


def execute_tool(name, arguments, config):
    """Dispatch a registered tool action with bounded retries.

    Returns a structured observation ``{"status", "tool", "arguments", "result",
    "error", "attempts", "elapsed"}`` where ``status`` is ``"ok"``, ``"failure"``
    (ordinary) or ``"infrastructure"``. Ordinary failures are returned as
    observations under the fixed protocol; infrastructure failures stay
    distinguishable so the caller can mark the record for resumption.
    """
    if name not in _available(config):
        return {
            "status": "failure", "tool": name, "arguments": dict(arguments or {}),
            "result": None, "error": f"unregistered tool {name!r}",
            "attempts": [], "elapsed": 0.0,
        }
    tools = _tool_config(config)
    timeout = float(tools.get("timeout_seconds", 30))
    max_attempts = max(1, int(tools.get("max_attempts", 3)))
    started = time.monotonic()
    attempts = []
    last_error = None
    last_kind = "failure"

    for attempt in range(1, max_attempts + 1):
        attempt_started = time.monotonic()
        try:
            result = _call_tool(name, arguments, config)
            attempts.append({"attempt": attempt, "status": "ok",
                             "elapsed": time.monotonic() - attempt_started})
            return {
                "status": "ok", "tool": name, "arguments": dict(arguments or {}),
                "result": result, "error": None, "attempts": attempts,
                "elapsed": time.monotonic() - started,
            }
        except ToolFailure as error:
            last_error, last_kind = str(error), "failure"
            attempts.append({"attempt": attempt, "status": "failure",
                             "error": str(error), "elapsed": time.monotonic() - attempt_started})
            if name in ("math_calc", "pybox"):
                break
        except InfrastructureFailure as error:
            last_error, last_kind = str(error), "infrastructure"
            attempts.append({"attempt": attempt, "status": "infrastructure",
                             "error": str(error), "elapsed": time.monotonic() - attempt_started})
        except (urllib.error.URLError, TimeoutError, OSError, ConnectionError) as error:
            last_error, last_kind = str(error), "failure"
            attempts.append({"attempt": attempt, "status": "failure",
                             "error": str(error), "elapsed": time.monotonic() - attempt_started})
        except Exception as error:  # noqa: BLE001 - surface unexpected errors as failures
            last_error, last_kind = str(error), "failure"
            attempts.append({"attempt": attempt, "status": "failure",
                             "error": str(error), "elapsed": time.monotonic() - attempt_started})

    return {
        "status": last_kind, "tool": name, "arguments": dict(arguments or {}),
        "result": None, "error": last_error, "attempts": attempts,
        "elapsed": time.monotonic() - started,
    }


# --------------------------------------------------------------------------- #
# Policy protocol helpers
# --------------------------------------------------------------------------- #
def _policy_client(config):
    policy = config.get("policy", {})
    model = config.get("model", {})
    url = policy.get("endpoint") or model.get("endpoint")
    name = policy.get("model") or model.get("name") or model.get("revision") or model.get("path")
    if not url:
        raise RuntimeError("policy.endpoint (or model.endpoint) must be configured")
    if not name:
        raise RuntimeError("policy.model (or model.name) must be configured")
    return ChatClient(
        url=url,
        model=name,
        key_env=policy.get("key_env", "BAAS_POLICY_API_KEY"),
        temperature=policy.get("temperature", 0.0),
        max_tokens=policy.get("max_tokens", 1024),
        timeout=policy.get("timeout", 120),
        thinking=model.get("thinking"),
        context_window=policy.get("context_window"), tokenizer_path=model.get("path"),
    )


def _protocol_versions(config):
    collection = config.get("collection", {})
    tools = config.get("tools", {})
    model = config.get("model", {})
    return {
        "protocol": collection.get("protocol_version") or "1",
        "continuation_policy": collection.get("continuation_policy_version") or "1",
        "index": tools.get("index_version") or "1",
        "model": model.get("revision") or model.get("name") or model.get("path", ""),
    }


def _validate_versions(snapshot, config):
    expected = _protocol_versions(config)
    for key, value in expected.items():
        actual = snapshot.versions.get(key)
        if actual is not None and actual != value:
            raise ValueError(
                f"version mismatch for {key!r}: snapshot {actual!r} != configured {value!r}"
            )


def _extract_json_object(text):
    """Return the last balanced JSON object in ``text`` that parses to a dict."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    best = None
    decoder = json.JSONDecoder()
    cursor = 0
    while (start := text.find("{", cursor)) >= 0:
        try:
            obj, cursor = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            cursor = start + 1
        else:
            best = obj
    return best


def _parse_tool_call(content):
    obj = _extract_json_object(content)
    if not isinstance(obj, dict):
        return None
    name = obj.get("tool") or obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = obj.get("arguments")
    if arguments is None:
        arguments = {key: value for key, value in obj.items() if key not in ("tool", "name")}
    if not isinstance(arguments, dict):
        return None
    return name.strip(), arguments


def _parse_final_answer(content):
    content = content or ""
    match = _ANSWER_TAG_RE.search(content)
    if match and match.group(1).strip():
        return match.group(1).strip()
    obj = _extract_json_object(content)
    if isinstance(obj, dict) and obj.get("answer") is not None:
        return str(obj["answer"])
    return None


def _observation_content(observation):
    if observation.get("status") == "ok":
        if observation.get("tool") == "math_calc":
            calculation = {k: observation.get(k) for k in ("arguments", "result")}
            return ("Intermediate calculation: " + json.dumps(calculation, ensure_ascii=False)
                    + ". Check that this expression models the question and accounts for all constraints before answering.")
        return "Tool result:\n" + json.dumps(observation.get("result"), ensure_ascii=False)
    return "Tool failed: " + str(observation.get("error"))


def _accumulate_usage(total, usage):
    for key in ("prompt_tokens", "completion_tokens"):
        total[key] = total.get(key, 0) + int(usage.get(key) or 0)
    return total


def _add_usage(left, right):
    result = dict(left)
    for key, value in (right or {}).items():
        if key in ("prompt_tokens", "completion_tokens", "tool_calls", "planning_tokens", "retries"):
            result[key] = result.get(key, 0) + int(value or 0)
    return result


def _render_context(context):
    if not context:
        return ""
    parts = []
    for item in context:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            title, sentences = item[0], item[1]
            if isinstance(sentences, (list, tuple)):
                sentences = " ".join(str(s) for s in sentences)
            parts.append(f"[{title}] {sentences}")
        else:
            parts.append(str(item))
    return "\n".join(parts)


def _question_messages(question, config=None):
    system = (
        "You are a helpful assistant that answers a question accurately. You may "
        "retrieve evidence with search/fetch tools or answer from your own knowledge."
    )
    if _math_mode(config or {}):
        from tools.math_calc import DESCRIPTION
        system = DESCRIPTION
    if "pybox" in _available(config or {}):
        system = ("Solve the problem. For useful calculations request pybox with arguments "
                  '{"code":"print(2+2)"}. Supply self-contained Python with imports and print the result. '
                  "Each call uses a fresh offline sandbox. Return the requested decision JSON.")
    content = str(question["question"])
    context = _render_context(question.get("context"))
    if context:
        content += "\n\nContext:\n" + context
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]


# --------------------------------------------------------------------------- #
# Checkpoint proposal
# --------------------------------------------------------------------------- #
_PROPOSAL_INSTRUCTION = (
    "Propose the next subtask for solving the question. Respond with a single JSON "
    "object containing exactly these keys: capability (one of "
    f"{list(DIMENSIONS)}), subtask (a short imperative sentence), inputs (what is "
    "already known), expected_output (what the subtask must produce), tool_name (a "
    "registered candidate tool name or null), tool_arguments (an object of arguments, or null), "
    "original_decision ('I' for internal or 'E' for external). Always provide a candidate "
    "search/fetch action for retrieval capabilities, even when choosing I. "
    "If the original question is solved, return only an object with the key answer. "
    "Output nothing outside the JSON object."
)


def _snapshot_dir(config):
    root = config.get("output_dir") or config.get("data", {}).get("output_dir")
    if not root:
        return None
    return Path(root) / "snapshots"


def _parse_proposal(text, config):
    obj = _extract_json_object(text)
    if not isinstance(obj, dict):
        raise ValueError("policy proposal was not a JSON object")
    if "answer" in obj:
        return {"answer": str(obj["answer"])}
    capability = obj.get("capability")
    if capability not in DIMENSIONS:
        raise ValueError(f"proposal has unknown capability {capability!r}")
    subtask = obj.get("subtask")
    if not isinstance(subtask, str) or not subtask.strip():
        raise ValueError("proposal requires a non-empty subtask")
    enabled = set(config.get("collection", {}).get("enabled_dimensions", list(DIMENSIONS)))
    tool_name = obj.get("tool_name")
    tool_arguments = obj.get("tool_arguments")
    if capability in enabled and tool_name not in _available(config):
        raise ValueError(f"enabled capability {capability!r} requires a registered external tool")
    if not isinstance(tool_arguments, dict):
        tool_arguments = {} if tool_name is None else None
    if tool_name is not None and tool_arguments is None:
        raise ValueError("tool_arguments must be an object when tool_name is set")
    original_decision = obj.get("original_decision")
    if original_decision not in {"I", "E"}:
        raise ValueError("proposal requires original_decision I or E")
    return {
        "original_decision": original_decision,
        "capability": capability,
        "subtask": subtask.strip(),
        "inputs": obj.get("inputs"),
        "expected_output": obj.get("expected_output"),
        "tool_name": tool_name,
        "tool_arguments": tool_arguments or {},
    }


def propose_checkpoint(state, config):
    """Ask the frozen policy for the next subtask and persist a Snapshot.

    ``state`` must carry ``question_id``, ``split`` and the visible ``messages``.
    The proposal generation cost is returned alongside so whole-task accounting
    can include planning overhead. The resulting :class:`Snapshot` is written to
    ``<output_dir>/snapshots/<checkpoint_id>.json`` before any branch is chosen.
    """
    question_id = state["question_id"]
    split = state.get("split", "train")
    messages = state.get("messages")
    if not messages:
        raise ValueError("propose_checkpoint requires a visible 'messages' list")

    client = _policy_client(config)
    instruction = _PROPOSAL_INSTRUCTION
    if _math_mode(config):
        instruction = instruction.replace("search/fetch action for retrieval capabilities",
                                          "math_calc action for arithmetic capabilities")
    malformed = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for attempt in range(3 if _math_mode(config) else 1):
        response = client.complete(
            list(messages) + [{"role": "user", "content": instruction}],
            seed=state.get("seed", 0) + attempt,
        )
        for key in usage:
            usage[key] += response["usage"][key]
        try:
            proposal = _parse_proposal(response.get("content") or "", config)
        except ValueError as exc:
            malformed.append(str(exc))
            instruction += " Return a valid JSON object; escape backslashes in string values."
        else:
            response["usage"] = usage
            break
    else:
        raise InvalidProposal("; ".join(malformed))
    if "answer" in proposal:
        return {"snapshot": None, "proposal": proposal, "usage": response["usage"],
                "path": None}

    remaining_calls = int(state.get("remaining_calls", 4))
    snapshot = Snapshot(
        question_id=question_id,
        split=split,
        messages=[dict(message) for message in messages],
        dimension=proposal["capability"],
        subtask=proposal["subtask"],
        tool_name=proposal["tool_name"],
        tool_arguments=dict(proposal["tool_arguments"]),
        remaining_calls=remaining_calls,
        versions=_protocol_versions(config),
        original_decision=proposal["original_decision"],
    )

    path = None
    snapshot_dir = _snapshot_dir(config)
    if snapshot_dir is not None:
        path = snapshot_dir / f"{snapshot.checkpoint_id}.json"
        snapshot.save(path)

    return {
        "snapshot": snapshot,
        "proposal": proposal,
        "usage": response["usage"],
        "path": str(path) if path else None,
    }


# --------------------------------------------------------------------------- #
# Branch and whole-question execution
# --------------------------------------------------------------------------- #
def _max_iterations(config, budget_calls):
    return int(config.get("collection", {}).get("max_policy_iterations", budget_calls + 4))


def _run_policy_loop(model_client, messages, seed, config, denied_tools, resources,
                     usage, events, stop_fn):
    """Run the frozen policy until ``stop_fn`` fires or the budget runs out.

    Mutates ``messages``, ``resources``, ``usage`` and ``events`` in place and
    returns ``(value, status)`` where ``status`` is ``"completed"``,
    ``"budget_exhausted"`` or ``"infrastructure_interruption"``.
    """
    for _ in range(_max_iterations(config, resources["remaining_calls"])):
        response = model_client.complete(messages, seed)
        _accumulate_usage(usage, response["usage"])
        content = (response.get("content") or "").strip()
        events.append({"type": "completion", "content": content, "usage": response["usage"]})
        messages.append({"role": "assistant", "content": content})

        stop, value = stop_fn(content)
        if stop:
            return value, "completed"

        tool_call = _parse_tool_call(content)
        if tool_call is not None:
            name, arguments = tool_call
            if name in denied_tools:
                events.append({"type": "tool_denied", "tool": name})
                messages.append({"role": "user",
                                 "content": f"Tool '{name}' is not available for this step."})
                continue
            if resources["remaining_calls"] <= 0:
                events.append({"type": "budget_exhausted", "reason": "no tool calls remaining"})
                return None, "budget_exhausted"
            observation = execute_tool(name, arguments, config)
            usage["tool_calls"] = usage.get("tool_calls", 0) + 1
            resources["remaining_calls"] -= 1
            events.append({"type": "tool", "tool": name, "arguments": arguments,
                           "observation": observation})
            if observation["status"] == "infrastructure":
                events.append({"type": "infrastructure_interruption",
                               "error": observation.get("error")})
                return None, "infrastructure_interruption"
            messages.append({"role": "user", "content": _observation_content(observation)})
            continue

        messages.append({"role": "user",
                         "content": "Continue working, or emit the requested result."})
    return None, "budget_exhausted"


def _subtask_stop(content):
    if _parse_tool_call(content) is None:
        return True, content
    return False, None


def _answer_stop(content):
    answer = _parse_final_answer(content)
    if answer is not None:
        return True, answer
    return False, None


def _subtask_instruction(snapshot, branch):
    lines = [f"Solve this subtask now: {snapshot.subtask}"]
    if branch == "I":
        lines.append(
            f"The tool '{snapshot.tool_name}' is NOT available for this subtask; "
            "complete it from the current context only."
        )
    else:
        lines.append("Use the tool observation above to complete the subtask.")
    lines.append("Respond with the subtask result as plain text.")
    return "\n".join(lines)


def _branch_result(snapshot, branch, seed, messages, events, usage, final_answer, termination):
    return {
        "checkpoint_id": snapshot.checkpoint_id,
        "question_id": snapshot.question_id,
        "split": snapshot.split,
        "dimension": snapshot.dimension,
        "subtask": snapshot.subtask,
        "branch": branch,
        "seed": seed,
        "final_answer": final_answer,
        "termination": termination,
        "messages": messages,
        "events": events,
        "usage": usage,
    }


def run_branch(snapshot, branch, seed, model_client, config, continue_to_answer=True):
    """Run one I/E continuation from an immutable snapshot.

    ``branch`` is ``"I"`` (target tool prohibited while the subtask is solved)
    or ``"E"`` (the prescribed action is executed and its observation appended).
    After the subtask finishes, both branches continue under identical full tool
    permissions until a final answer is emitted or the budget is exhausted.
    """
    if branch not in ("I", "E"):
        raise ValueError("branch must be 'I' or 'E'")
    _validate_versions(snapshot, config)

    messages = [dict(message) for message in snapshot.messages]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "tool_calls": 0, "retries": 0}
    resources = {"remaining_calls": int(snapshot.remaining_calls)}
    events = []

    if branch == "E":
        if resources["remaining_calls"] <= 0:
            return _branch_result(snapshot, branch, seed, messages, events, usage,
                                  None, "budget_exhausted")
        observation = execute_tool(snapshot.tool_name, snapshot.tool_arguments, config)
        usage["tool_calls"] += 1
        resources["remaining_calls"] = max(0, resources["remaining_calls"] - 1)
        events.append({"type": "tool", "tool": snapshot.tool_name,
                       "arguments": dict(snapshot.tool_arguments),
                       "observation": observation})
        if observation["status"] == "infrastructure":
            events.append({"type": "infrastructure_interruption",
                           "error": observation.get("error")})
            return _branch_result(snapshot, branch, seed, messages, events, usage,
                                  None, "infrastructure_interruption")
        subtask_messages = messages + [
            {"role": "user", "content": _observation_content(observation)},
            {"role": "user", "content": _subtask_instruction(snapshot, branch)},
        ]
        denied = set()
    else:
        events.append({"type": "subtask", "branch": "I", "tool_denied": snapshot.tool_name})
        subtask_messages = messages + [
            {"role": "user", "content": _subtask_instruction(snapshot, branch)},
        ]
        denied = set(config.get("collection", {}).get("denied_tools", {}).get(
            snapshot.dimension, _available(config)))

    subtask_result, subtask_status = _run_policy_loop(
        model_client, subtask_messages, seed, config, denied, resources, usage,
        events, _subtask_stop,
    )
    if subtask_status != "completed":
        return _branch_result(snapshot, branch, seed, subtask_messages, events, usage,
                              None, subtask_status)

    if not continue_to_answer:
        return _branch_result(snapshot, branch, seed, subtask_messages, events, usage,
                              None, "subtask_completed")

    continuation_messages = subtask_messages + [{
        "role": "user",
        "content": (f"Subtask result: {subtask_result}\n\n"
                    "Now answer the original question. End with a final answer."),
    }]
    answer, status = _run_policy_loop(
        model_client, continuation_messages, seed, config, set(), resources, usage,
        events, _answer_stop,
    )
    return _branch_result(snapshot, branch, seed, continuation_messages, events, usage,
                          answer, status)


def _fallback_decision(snapshot, config):
    fallback = config.get("deployment", {}).get("fallback_policy")
    if fallback in ("internal", "I"):
        return "I"
    if fallback in ("external", "E"):
        return "E"
    return snapshot.original_decision


def run_question(question, routing_policy, config):
    """Run a whole question from its agent-visible input under a routing policy.

    ``routing_policy`` is a callable ``(snapshot, config) -> "I" | "E" | None``;
    ``None`` triggers the registered fallback for untrained capabilities. The
    returned usage includes planning (proposal) and routing overhead in
    ``planning_tokens`` plus the whole-task model and tool usage.
    """
    question_id = question["id"]
    split = question.get("split", "validation")
    seed = int(config.get("deployment", {}).get("seed", 0))
    model_client = _policy_client(config)

    messages = _question_messages(question, config)
    budget_calls = int(config.get("collection", {}).get("max_calls", 8))
    max_steps = int(config.get("collection", {}).get("max_subtasks", budget_calls))
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "tool_calls": 0,
                   "planning_tokens": 0}
    events = []
    final_answer = None
    termination = "budget_exhausted"

    for _ in range(max_steps):
        state = {
            "question_id": question_id, "split": split, "messages": messages,
            "remaining_calls": budget_calls, "seed": seed,
        }
        proposal = propose_checkpoint(state, config)
        _accumulate_usage(total_usage, proposal["usage"])
        total_usage["planning_tokens"] = total_usage.get("planning_tokens", 0) + (
            proposal["usage"].get("prompt_tokens", 0) + proposal["usage"].get("completion_tokens", 0)
        )
        if proposal["snapshot"] is None:
            final_answer = proposal["proposal"]["answer"]
            termination = "completed"
            break
        events.append({"type": "proposal", "proposal": proposal["proposal"],
                       "checkpoint_id": proposal["snapshot"].checkpoint_id})
        snapshot = proposal["snapshot"]

        enabled = config.get("collection", {}).get("enabled_dimensions", DIMENSIONS)
        decision = routing_policy(snapshot, config) if snapshot.dimension in enabled else None
        if decision is None:
            decision = _fallback_decision(snapshot, config)
        decision = str(decision)
        if decision not in ("I", "E"):
            raise ValueError(f"routing policy returned invalid decision {decision!r}")
        events.append({"type": "decision", "decision": decision,
                       "checkpoint_id": snapshot.checkpoint_id})

        branch_result = run_branch(snapshot, decision, seed, model_client, config,
                                   continue_to_answer=False)
        total_usage = _add_usage(total_usage, branch_result["usage"])
        events.extend(branch_result["events"])
        messages = branch_result["messages"]
        budget_calls = max(0, snapshot.remaining_calls - branch_result["usage"].get("tool_calls", 0))

        if branch_result["termination"] != "subtask_completed":
            termination = branch_result["termination"]
            break
        if branch_result["final_answer"] is not None:
            final_answer = branch_result["final_answer"]
            termination = branch_result["termination"]
            break

    return {
        "question_id": question_id,
        "split": split,
        "final_answer": final_answer,
        "termination": termination,
        "messages": messages,
        "events": events,
        "usage": total_usage,
    }
