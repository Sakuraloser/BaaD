"""Collect paired internal/external continuations of the same declared subtask."""
import html
import re
from pathlib import Path

from . import harness
from .snapshot import Snapshot

SYSTEM = """Solve the problem. Give the final answer inside <answer>...</answer>.
When computation would help, state the quantity and purpose inside <subtask>...</subtask>.
Wait there: the harness chooses and opens the route. Inside <intern>, solve this step
without Python, state an intermediate result or difficulty, then close </intern>.
Inside <extern>, write one self-contained Python script inside <code>...</code> and
print its result. After the interpreter reply, state the intermediate conclusion and
close </extern>. After either route closes you may request a new subtask or answer.
When the harness opens <answer>, complete only the final answer and close it."""
CONTROL = re.compile(r"</?(?:intern|extern|subtask|answer|interpreter|code)>")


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

    def branch(route, seq, remaining, subtask, external):
        name = "extern" if external else "intern"
        seq += "<" + name + ">"
        spent = 0
        observation = None
        if external:
            seq += "<code>"
            reply, spent = generate(route + "_code", seq, ["</code>"])
            body = reply["content"] or ""
            seq += body
            if not body.endswith("</code>"):
                return fail(node(seq, spent, reply), "incomplete_code")
            code = body[:-7].strip()
            code = re.sub(r"^\x60\x60\x60(?:python)?\s*|\s*\x60\x60\x60$", "", code).strip()
            observation = cached(route + "_exec", lambda: harness.execute_tool("pybox", {"code":code}, config))
            if observation["status"] == "infrastructure":
                raise RuntimeError(observation["error"])
            output = observation["result"] if observation["status"] == "ok" else observation["error"]
            seq += "<interpreter>" + html.escape(str(output)) + "</interpreter>"
        end = "</" + name + ">"
        reply, cost = generate(route + "_step", seq, [end,"<code>","<subtask>","<answer>"])
        body = reply["content"] or ""
        seq += body
        conclusion = body[:-len(end)].strip() if body.endswith(end) else ""
        if not conclusion or CONTROL.search(conclusion):
            result = fail(node(seq, spent + cost, reply), "invalid_" + name)
        else:
            result = visit(route, seq, remaining, spent + cost, subtask)
        if observation is not None:
            result["incoming_observation"] = observation
        return result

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
            n["children"][action] = branch(route+action,seq,remaining-1,normalized,action=="E")
        return n

    return visit("", "", settings["max_calls"], 0, None)
