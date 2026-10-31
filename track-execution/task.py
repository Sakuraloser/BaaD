# -*- coding: utf-8 -*-
"""任务适配：把任意数据集样本归一化成统一结构 {input, gold, meta}。"""


class TaskAdapter:
    """把一条原始样本归一化成统一结构 {input, gold, meta}。"""

    def normalize(self, sample: dict) -> dict:
        raise NotImplementedError


class FieldTaskAdapter(TaskAdapter):
    """从指定字段取问题和答案（现状行为）。"""

    def __init__(self, question_field: str = "question", answer_field: str = "answer"):
        self.question_field = question_field
        self.answer_field = answer_field

    def normalize(self, sample: dict) -> dict:
        return {
            "input": sample.get(self.question_field) or "",
            "gold": sample.get(self.answer_field, ""),
            "meta": sample,  # 保留原始字段，复杂适配器/评测器可用
        }


TASK_ADAPTERS = {"field": FieldTaskAdapter}


def build_task_adapter(name: str, **kwargs) -> TaskAdapter:
    cls = TASK_ADAPTERS.get(name)
    if cls is None:
        raise ValueError(f"未知任务适配器 {name!r}，可用: {list(TASK_ADAPTERS)}")
    return cls(**kwargs)
