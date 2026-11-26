"""Collect paired internal/external continuations of the same declared subtask."""
import html
import re
from pathlib import Path

from . import harness
from .snapshot import Snapshot

SYSTEM = """You are the planner. Identify the next unresolved part of the problem and delegate
it before doing its calculation, derivation, or verification yourself.
When work remains, output only <subtask>one standalone question</subtask> and stop.
State what the executor must determine and the required output form. Include the
known inputs, definitions, units and constraints it needs. Do not include a proposed
answer, worked steps, code, route choice, or commentary outside the tags.
After a step_result, use the returned information as context. If information was
missing, restate the subtask with the missing conditions. If another operation is
needed, delegate it. When the givens and completed results already establish the final
answer, output only <answer>the final answer</answer>. If the harness has already
opened <answer>, supply the final answer and closing tag directly."""

INTERNAL = """Complete only the standalone task below without tools. Return its
deliverable and any conditions needed for validity; include derivation only when
requested or necessary. If information is missing, return INSUFFICIENT: followed
by the specific missing information. Do not infer a larger problem."""

EXTERNAL = """Complete only the standalone task below using one offline Python
execution. Write a self-contained script inside <code>...</code>. Import required
modules and print the requested deliverable, preserving exact values unless an
approximation is requested. Do not generate interpreter output. If essential
information is missing, return INSUFFICIENT: followed by the missing information."""

CONTROL = re.compile(r"</?(?:intern|extern|subtask|answer|interpreter|code|step_result)(?:\s[^>]*)?>")


def collect_branches(question, reference, config, policy, judge, cached):
    settings = config["collection"]
    initial = harness._question_messages(question, config)
    initial[0] = {"role": "system", "content": SYSTEM}

    def generate(key, seq, stops):
        response = cached(key, lambda: policy.continue_sequence(initial, seq, settings["seed"], stops))
        usage = response["usage"]
        return response, usage["prompt_tokens"] + usage["completion_tokens"]

    def node(seq, cost, response):
        return dict(messages=initial + [{"role": "assistant", "content": seq}], edge_tokens=cost,
                    usage=response["usage"], finish_reason=response.get("finish_reason"),
                    requested_max_tokens=response.get("requested_max_tokens"))

    def fail(n, reason):
        if n["finish_reason"] == "context_exhausted":
            reason = "context_exhausted"
        n.update(answer="", termination=reason, answer_source="missing", judge_version=judge.version,
                 judge_usage=[], judge=dict(status="uncertain", correct=None, reason=reason))
        return n

    def execute_subtask(route, subtask, external):
        messages = [{"role": "system", "content": EXTERNAL if external else INTERNAL},
                    {"role": "user", "content": subtask}]
        reply = cached(route + "_executor", lambda: policy.complete(
            messages, settings["seed"], stop=["</code>"] if external else None))
        text = (reply["content"] or "").strip()
        trace = dict(messages=messages, response=reply)
        status, output = "ok", text
        if reply.get("finish_reason") in ("length", "context_exhausted"):
            status, output = "truncated", "Executor could not finish within its token budget."
        elif text.startswith("INSUFFICIENT:"):
            status, output = "insufficient", text.partition(":")[2].strip()
        elif external:
            block = re.fullmatch(r"<code>(.*?)</code>", text, re.S)
            if block:
                code = re.sub(r"^```(?:python)?\s*|\s*```$", "", block[1].strip()).strip()
                obs = cached(route + "_exec", lambda: harness.execute_tool("pybox", {"code": code}, config))
                if obs["status"] == "infrastructure":
                    raise RuntimeError(obs["error"])
                trace["observation"] = obs
                status = obs["status"]
                output = obs["result"] if status == "ok" else obs["error"]
            else:
                status, output = "invalid_format", "Expected a single complete Python code block."
        elif CONTROL.search(text):
            status, output = "invalid_format", "Expected a standalone deliverable."
        if not str(output or "").strip():
            status, output = "empty", "No deliverable returned."
        trace.update(status=status, output=output)
        return trace

    def visit(route, seq, remaining, incoming, previous):
        forced = remaining == 0
        if forced:
            seq += "<answer>"
        reply, cost = generate(route + "_decision", seq, ["</answer>", "</subtask>"])
        body = reply["content"] or ""
        seq += body
        n = node(seq, incoming + cost, reply)
        text = ("<answer>" if forced else "") + body
        match = re.search(r"<(answer|subtask)>(.*?)</\1>\s*$", text, re.S)
        if not match or CONTROL.search(text[:match.start()]) or CONTROL.search(match[2]) or not match[2].strip():
            if reply.get("finish_reason") == "length" and body.strip():
                messages = [{"role":"system","content":"Copy the verbatim unambiguous final conclusion from the draft. Do not solve. Return only <answer>...</answer>, empty if uncertain."},
                            {"role":"user","content":question["question"]+"\nDraft:\n"+body}]
                fixed = cached(route+"_extract",lambda:policy.complete(messages,settings["seed"],stop=["</answer>"]))
                value = re.fullmatch(r"\s*<answer>(.*?)</answer>\s*",fixed["content"] or "",re.S)
                n["extraction_usage"] = fixed["usage"]
                n["edge_tokens"] += sum(fixed["usage"][k] for k in ("prompt_tokens","completion_tokens"))
                if value and value[1].strip() and value[1].strip() in body and not CONTROL.search(value[1]):
                    answer = value[1].strip()
                    n.update(answer=answer,answer_source="extracted",termination="answered",**judge.score(question["question"],reference,answer))
                    return n
            return fail(n,"invalid_decision")
        value = match[2].strip()
        if match[1] == "answer":
            n.update(answer=value,answer_source="native",termination="answered",**judge.score(question["question"],reference,value))
            return n
        if forced:
            return fail(n,"decision_budget_exhausted")
        snap = Snapshot(question["id"],question["split"],n["messages"],"arithmetic",value,"pybox",{},
                        remaining,harness._protocol_versions(config),"E")
        snap.save(Path(config["output_dir"])/"snapshots"/(snap.checkpoint_id+".json"))
        n.update(checkpoint_id=snap.checkpoint_id,repeated_subtask=" ".join(value.split()).casefold()==previous,
                 children={})
        normalized = " ".join(value.split()).casefold()
        for action in ("I","E"):
            child_route = route + action
            trace = execute_subtask(child_route, value, action == "E")
            feedback = '<step_result status="{}">{}</step_result>'.format(
                trace["status"], html.escape(str(trace["output"])))
            usage = trace["response"]["usage"]
            child = visit(child_route, seq + feedback, remaining - 1,
                          usage["prompt_tokens"] + usage["completion_tokens"], normalized)
            child["executor"] = trace
            n["children"][action] = child
        return n

    return visit("", "", settings["max_calls"], 0, None)
