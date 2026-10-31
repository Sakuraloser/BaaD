# -*- coding: utf-8 -*-
"""主体运行（纯编排）：解析参数 → 装配各组件 → 跑双轨循环 → 出报告。异步版。"""
import argparse
import asyncio
import os

from openai import AsyncOpenAI

from agent import solve
from dataset_loader import load_examples, resolve_dataset
from model_loader import resolve_model
from reporter import build_report
from scorer import LLMJudgeScorer, build_scorer
from task import build_task_adapter
from tool_loader import ToolSet, build_tool_provider


async def main() -> None:
    p = argparse.ArgumentParser(description="通用 harness 双轨评估器")
    p.add_argument("--base-dir", default="/data/liyuetong_2026", help="models/datasets/tools 的根目录")
    p.add_argument("--model", default=os.environ.get("MODEL_NAME", "Qwen/Qwen3-32B"), help="模型名（或在 base-dir/models/ 下）")
    p.add_argument("--dataset", default="", help="数据集（base-dir/datasets/ 下，或 repo:config 走 HF）")
    p.add_argument("--dataset-split", default="validation", help="HF 加载时的 split")
    p.add_argument("--tools", default="", help="工具名，逗号分隔（base-dir/tools/<name>.py）")
    p.add_argument("--tools-file", default="", help="从文件读取工具/servers 列表（每行一个，# 注释 / 空行忽略）")
    p.add_argument("--tool-source", default="local", choices=["local"], help="工具来源：local=本地.py")
    p.add_argument("--task-adapter", default="field", help="任务适配器（field=按字段取题/答）")
    p.add_argument("--scorer", default="exact_f1", help="评测器（exact_f1=EM/F1/contains）")
    p.add_argument("--question-field", default="question", help="问题字段名")
    p.add_argument("--answer-field", default="answer", help="答案字段名")
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument("--max-turns", type=int, default=6)
    p.add_argument("--max-concurrency", type=int, default=2, help="并发处理的样本数（默认 2）")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--out", default="harness_eval_report.txt")
    p.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8010/v1"))
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    p.add_argument("--judge", action="store_true", help="启用 LLM-judge 作为主评测指标")
    p.add_argument("--judge-model", default="", help="裁判模型名（默认与被评模型相同）")
    p.add_argument("--judge-base-url", default="", help="裁判 vLLM base_url（默认与 --vllm-base-url 相同）")
    p.add_argument("--judge-api-key", default="", help="裁判 API key")
    args = p.parse_args()

    if not args.dataset:
        p.error("必须指定 --dataset")

    model = resolve_model(args.model, args.base_dir)
    dataset = resolve_dataset(args.dataset, args.base_dir)
    tool_names = [t.strip() for t in args.tools.split(",") if t.strip()]
    if args.tools_file:
        with open(args.tools_file, encoding="utf-8") as _tf:
            for _line in _tf:
                _line = _line.strip()
                if _line and not _line.startswith("#"):
                    tool_names.append(_line)

    provider = build_tool_provider(args.tool_source, args.base_dir)
    toolset = ToolSet(provider.load(tool_names))
    adapter = build_task_adapter(args.task_adapter,
                                 question_field=args.question_field,
                                 answer_field=args.answer_field)
    scorer = build_scorer(args.scorer)

    print(f"模型   : {model}")
    print(f"数据   : {dataset}")
    print(f"工具   : {list(toolset.impl.keys()) or '(无)'}")
    print(f"评测器 : {args.scorer}")
    if not toolset:
        print("警告：未指定 --tools，τ_out 轨迹将无法调用任何工具。")

    examples = load_examples(dataset, args.dataset_split)
    examples = examples[: min(args.max_samples, len(examples))]
    print(f"加载样本 {len(examples)} 条，开始双轨评估 ...")

    client = AsyncOpenAI(base_url=args.vllm_base_url, api_key=args.api_key)
    if args.judge:
        jm = model if not args.judge_model else resolve_model(args.judge_model, args.base_dir)
        jurl = args.judge_base_url or args.vllm_base_url
        jclient = client if jurl == args.vllm_base_url else AsyncOpenAI(base_url=jurl, api_key=(args.judge_api_key or args.api_key))
        scorer = LLMJudgeScorer(jclient, jm)
        print(f"裁判   : {jm}  @ {jurl}")

    sem = asyncio.Semaphore(args.max_concurrency)

    async def process_sample(i: int, ex) -> dict:
        async with sem:
            norm = adapter.normalize(ex)
            q = norm["input"]
            gold = norm["gold"]
            row = {"q": q or "", "gold": gold, "r_in": None, "r_out": None, "error": None}
            if not q:
                row["error"] = "缺少问题字段"
                return row
            try:
                r_in, r_out = await asyncio.gather(
                    solve(client, model, toolset, q, use_harness=False,
                          max_turns=args.max_turns, thinking=args.thinking),
                    solve(client, model, toolset, q, use_harness=True,
                          max_turns=args.max_turns, thinking=args.thinking),
                )
                s_in, s_out = await asyncio.gather(
                    scorer.score(r_in["answer"], gold, question=q),
                    scorer.score(r_out["answer"], gold, question=q),
                )
                r_in.update(s_in)
                r_out.update(s_out)
                row["r_in"], row["r_out"] = r_in, r_out
                _j = f" judge in={int(r_in.get('judge', -1))} out={int(r_out.get('judge', -1))}" if "judge" in r_in else ""
                print(f"[{i}/{len(examples)}] EM in={int(r_in['em'])} out={int(r_out['em'])}{_j} "
                      f"token in={r_in['total_tokens']} out={r_out['total_tokens']} tools out={r_out['n_tool_calls']}")
            except Exception as e:  # noqa: BLE001
                row["error"] = repr(e)
                print(f"[{i}/{len(examples)}] ERROR: {e}")
            return row

    rows = await asyncio.gather(*[process_sample(i, ex) for i, ex in enumerate(examples, 1)])

    report = build_report(rows, model, args.vllm_base_url, dataset, args.max_samples, scorer.METRICS)
    print()
    print(report)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n报告已写入: {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
