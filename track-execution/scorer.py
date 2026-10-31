# -*- coding: utf-8 -*-
"""评测器：EM / F1 / contains / LLM-judge，及答案提取/归一化工具函数。"""
import collections
import json
import re


# ============================================================================
# Scorer 抽象
# ============================================================================
class Scorer:
    """评测器接口：给定原始回答和参考答案，返回指标 dict。

    子类用 METRICS 声明产出的指标（供报告数据驱动展示）：
      key     score() 返回字典里的键名
      label   汇总表显示的指标名
      short   逐样本明细里的短前缀（缺省用 key）
      fmt     格式化："pct"（0/1 聚合为百分比）或 "float"（均值小数）
    """

    METRICS = ()

    async def score(self, answer: str, gold: str, question: str = "") -> dict:
        raise NotImplementedError

    @property
    def metric_keys(self) -> list:
        return [m["key"] for m in self.METRICS]


class ExactF1Scorer(Scorer):
    """EM / token-F1 / contains（经典指标）。"""

    METRICS = (
        {"key": "em", "label": "正确率 EM", "short": "EM", "fmt": "pct"},
        {"key": "f1", "label": "token-F1 (平均)", "short": "F1", "fmt": "float"},
        {"key": "contains", "label": "contains (平均)", "short": "contains", "fmt": "pct"},
    )

    async def score(self, answer: str, gold: str, question: str = "") -> dict:
        pred = extract_answer(answer)
        pn, gn = normalize_answer(pred), normalize_answer(gold)
        if gn in ("yes", "no"):
            # yes/no 比较题：只看提取结果的首个词
            first = pn.split()[0] if pn.split() else ""
            em = (first == gn)
        else:
            em = (pn == gn)
        return {
            "em": bool(em),
            "f1": token_f1(pred, gold),
            "contains": bool(contains_answer(pred, gold)),
        }


class LLMJudgeScorer(Scorer):
    """EM/F1/contains + LLM-judge（judge 为主指标）。"""

    METRICS = (
        {"key": "judge", "label": "LLM-judge 正确率", "short": "judge", "fmt": "pct"},
        {"key": "em", "label": "正确率 EM", "short": "EM", "fmt": "pct"},
        {"key": "f1", "label": "token-F1 (平均)", "short": "F1", "fmt": "float"},
        {"key": "contains", "label": "contains (平均)", "short": "contains", "fmt": "pct"},
    )

    def __init__(self, client, judge_model: str):
        self.client = client
        self.judge_model = judge_model
        self._base = ExactF1Scorer()

    async def score(self, answer: str, gold: str, question: str = "") -> dict:
        d = await self._base.score(answer, gold, question)
        d["judge"] = bool(await judge_answer(self.client, self.judge_model, question, gold, answer))
        return d


SCORERS = {"exact_f1": ExactF1Scorer}


def build_scorer(name: str) -> Scorer:
    cls = SCORERS.get(name)
    if cls is None:
        raise ValueError(f"未知评测器 {name!r}，可用: {list(SCORERS)}")
    return cls()


# ============================================================================
# 答案提取与归一化
# ============================================================================
def normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff ]", " ", s)
    return " ".join(s.split())


def _strip_markdown(s: str) -> str:
    s = (s or "").replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"^\s*[-*]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*\d+[.)]\s+", "", s, flags=re.MULTILINE)
    return s


_ANSWER_PATTERNS = [
    r"(?i)(?:the\s+)?(?:final\s+|correct\s+)?answer\s*(?:is|[：:])\s*",
    r"(?:最终)?答案\s*[：:]\s*",
]


def _clip_answer(seg: str) -> str:
    seg = _strip_markdown(seg).strip()
    seg = re.split(r"[\n。；;]", seg)[0].strip()
    return seg.strip(" \t*_\"'.,，。:：;；")


def extract_answer(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""

    # 优先 1：整个文本就是 JSON 对象 {"answer": "..."}
    try:
        payload = json.loads(text)
        if isinstance(payload, dict) and "answer" in payload:
            return str(payload["answer"])
    except Exception:
        pass

    # 优先 2：文本里嵌着 {"answer": "..."}（模型可能在 JSON 前后加了说明）
    for m in re.finditer(r'\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', text, flags=re.DOTALL):
        return m.group(1).encode().decode("unicode_escape", errors="ignore")

    # 优先 3：<answer>...</answer> 标签（SAAS 风格）
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        seg = _clip_answer(m.group(1))
        if seg:
            return seg

    # 兜底：取"最后一次"出现的 answer is / answer: / 答案： 之后的内容
    last_end = -1
    for pat in _ANSWER_PATTERNS:
        for m in re.finditer(pat, text):
            last_end = max(last_end, m.end())
    if last_end >= 0:
        seg = _clip_answer(text[last_end:])
        if seg:
            return seg

    lines = [l for l in text.splitlines() if l.strip()]
    return _clip_answer(lines[-1]) if lines else _clip_answer(text)


# ============================================================================
# 评测指标函数
# ============================================================================
def exact_match(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def token_f1(pred: str, gold: str) -> float:
    pt = normalize_answer(pred).split()
    gt = normalize_answer(gold).split()
    if not pt or not gt:
        return 0.0
    common = collections.Counter(gt) & collections.Counter(pt)
    num = sum(common.values())
    if num == 0:
        return 0.0
    p = num / len(pt)
    r = num / len(gt)
    return 2 * p * r / (p + r)


def contains_answer(pred: str, gold: str) -> bool:
    g = normalize_answer(gold)
    return bool(g) and g in normalize_answer(pred)


# ============================================================================
# LLM-judge
# ============================================================================
_JUDGE_PROMPT = (
    "You are an evaluator. Determine whether the model's answer is correct and "
    "equivalent to the reference answer.\n"
    "Question: {question}\n"
    "Reference answer: {gold}\n"
    "Model answer: {pred}\n"
    "Reply with exactly one word: correct or incorrect."
)


async def judge_answer(client, model: str, question: str, gold: str, pred: str) -> bool:
    """用 LLM 判断 pred 是否等价于 gold；失败时回退到 contains。"""
    pred = extract_answer(pred or "")  # judge 也先提取答案，避免被推理文本干扰
    gold = str(gold or "")
    if not gold:
        return not pred
    try:
        prompt = _JUDGE_PROMPT.format(question=question or "", gold=gold, pred=pred)
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=32,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        out = (resp.choices[0].message.content or "").strip().lower()
        if "incorrect" in out:
            return False
        if "correct" in out:
            return True
    except Exception:
        pass
    return contains_answer(pred, gold)
