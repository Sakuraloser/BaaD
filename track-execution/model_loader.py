# -*- coding: utf-8 -*-
"""模型加载：把 --model 解析成传给 vLLM API 的模型字符串。"""
import os


def resolve_model(name: str, base_dir: str) -> str:
    """把 --model 解析成传给 vLLM API 的模型字符串。

    若 name 是已存在目录或 http/绝对/相对路径，原样返回；
    否则先尝试 <base_dir>/models/<name>，不存在就原样返回（当作 HF repo ID 交给 vLLM）。
    """
    if name and (os.path.isdir(name) or name.startswith(("/", "./", "../", "http"))):
        return name
    cand = os.path.join(base_dir, "models", name)
    return cand if os.path.isdir(cand) else name
