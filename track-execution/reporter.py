# -*- coding: utf-8 -*-
"""报告生成：把双轨结果汇总成对比报告（评分指标由 scorer.METRICS 数据驱动）。"""
import time

from scorer import extract_answer


def _pct(x): return f"{100 * x:.2f}%"


def _signed(x, nd=2): return f"{x:+.{nd}f}"


def _mean(xs): return sum(xs) / len(xs) if xs else 0.0


def _fmt_agg(vals, fmt):
    """汇总：均值聚合后格式化。"""
    m = _mean(vals)
    if fmt == "pct":
        return f"{100 * m:.2f}%"
    return f"{m:.4f}"  # float


def _fmt_sample(val, fmt):
    """逐样本单值格式化。"""
    if fmt == "pct":
        return f"{int(val)}"
    return f"{val:.3f}"


def build_report(rows, model, base_url, ds_label, n_requested, metrics) -> str:
    """metrics：scorer.METRICS（评分指标声明，报告据此动态生成评分行）。"""
    ok = [r for r in rows if r.get("error") is None]
    n, n_ok = len(rows), len(ok)
    primary = metrics[0]["key"] if metrics else "em"

    def agg(key):
        return ([r["r_in"].get(key, 0) for r in ok], [r["r_out"].get(key, 0) for r in ok])

    tok_in, tok_out = agg("total_tokens")
    lat_in, lat_out = agg("latency_s")
    tool_out = [r["r_out"].get("n_tool_calls", 0) for r in ok]

    L = []
    L.append("=" * 90)
    L.append("通用 harness 双轨评估报告")
    L.append("=" * 90)
    L.append(f"时间      : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"模型      : {model}")
    L.append(f"vLLM      : {base_url}")
    L.append(f"数据      : {ds_label}")
    L.append(f"请求样本  : {n_requested}，实际评估 {n_ok}，出错 {n - n_ok}")
    L.append("")
    L.append("-" * 90)
    L.append("汇总对比")
    L.append("-" * 90)
    L.append(f"{'指标':<28}{'τ_in 纯内化':>16}{'τ_out Harness':>16}{'Δ (out-in)':>16}")

    # 评分指标（数据驱动，来自 scorer.METRICS）
    for m in metrics:
        in_vals, out_vals = agg(m["key"])
        in_str = _fmt_agg(in_vals, m["fmt"])
        out_str = _fmt_agg(out_vals, m["fmt"])
        delta = _mean(out_vals) - _mean(in_vals)
        L.append(f"{m['label']:<28}{in_str:>16}{out_str:>16}{_signed(delta):>16}")

    # 成本指标（固定，来自 agent 记账）
    L.append(f"{'总 token':<28}{sum(tok_in):>16}{sum(tok_out):>16}{_signed(sum(tok_out) - sum(tok_in)):>16}")
    L.append(f"{'平均 token/样本':<28}{_mean(tok_in):>16.1f}{_mean(tok_out):>16.1f}{_signed(_mean(tok_out) - _mean(tok_in), 1):>16}")
    L.append(f"{'平均延迟(s)':<28}{_mean(lat_in):>16.2f}{_mean(lat_out):>16.2f}{_signed(_mean(lat_out) - _mean(lat_in)):>16}")
    L.append(f"{'总工具调用次数':<28}{0:>16}{sum(tool_out):>16}{_signed(sum(tool_out)):>16}")
    L.append("")
    _plabel = metrics[0].get("label", "EM") if metrics else "EM"
    L.append(f"注：ΔR = {_plabel} 的 out-in（边际收益）；ΔC = token/延迟/工具调用差（边际成本）。")
    L.append("")
    L.append("-" * 90)
    L.append("逐样本明细")
    L.append("-" * 90)
    for i, r in enumerate(rows, 1):
        L.append(f"[{i}] Q: {r['q'][:200]}")
        L.append(f"    gold: {str(r['gold'])[:120]}")
        if r.get("error"):
            L.append(f"    ERROR: {r['error']}")
            continue
        ri, ro = r["r_in"], r["r_out"]
        dr = int(ro.get(primary, 0)) - int(ri.get(primary, 0))
        in_metrics = " ".join(
            f"{m.get('short', m['key'])}={_fmt_sample(ri.get(m['key'], 0), m['fmt'])}" for m in metrics)
        out_metrics = " ".join(
            f"{m.get('short', m['key'])}={_fmt_sample(ro.get(m['key'], 0), m['fmt'])}" for m in metrics)
        L.append(f"    τ_in : {in_metrics} token={ri['total_tokens']} 延迟={ri['latency_s']}s tools={ri['n_tool_calls']}")
        L.append(f"          ans(提取) = {extract_answer(ri['answer'])!r}")
        L.append(f"          raw(完整) = {ri['answer']!r}")
        L.append(f"    τ_out: {out_metrics} token={ro['total_tokens']} 延迟={ro['latency_s']}s tools={ro['n_tool_calls']}")
        L.append(f"          ans(提取) = {extract_answer(ro['answer'])!r}")
        L.append(f"          raw(完整) = {ro['answer']!r}   ΔR={dr:+d}")
    L.append("")
    L.append("=" * 90)
    return "\n".join(L)
