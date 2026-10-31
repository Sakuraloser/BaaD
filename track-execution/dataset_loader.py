# -*- coding: utf-8 -*-
"""数据集加载：本地文件/目录 或 HF repo（含 repo:config），统一走 datasets.load_dataset。"""
import glob
import os


def resolve_dataset(name: str, base_dir: str) -> str:
    """把 --dataset 解析成数据路径；解析不到就当作 HF repo（或 repo:config）原样返回。"""
    if name and (os.path.isfile(name) or os.path.isdir(name)):
        return name
    cand = os.path.join(base_dir, "datasets", name)
    return cand if (os.path.isfile(cand) or os.path.isdir(cand)) else name


def _dataset_to_list(ds) -> list:
    if hasattr(ds, "keys"):  # DatasetDict
        ds = list(ds.values())[0]
    return list(ds)


def _load_parquet(files) -> list:
    from datasets import load_dataset
    return _dataset_to_list(load_dataset("parquet", data_files=files))


def _load_json(files) -> list:
    from datasets import load_dataset
    return _dataset_to_list(load_dataset("json", data_files=files))


def load_examples(dataset: str, split: str) -> list:
    """返回原始样本列表（list of dict）；统一用 datasets.load_dataset 加载。

    支持：本地文件（parquet/json/jsonl）、本地目录、HF repo（"repo" 或 "repo:config"）。
    """
    from datasets import load_dataset

    # HF repo（可带 config）："repo:config"，如 "hotpotqa/hotpot_qa:distractor"
    if ":" in dataset and not (os.path.isfile(dataset) or os.path.isdir(dataset)):
        repo, config = dataset.split(":", 1)
        return _dataset_to_list(load_dataset(repo, config, split=split))

    if os.path.isfile(dataset):
        if dataset.endswith(".parquet"):
            return _load_parquet(dataset)
        # json / jsonl 统一交给 load_dataset 的 json builder（自动识别 .jsonl）
        return _load_json(dataset)

    if os.path.isdir(dataset):
        parquets = sorted(glob.glob(os.path.join(dataset, "**", "*.parquet"), recursive=True))
        if parquets:
            chosen = [f for f in parquets if split in os.path.basename(f)]
            return _load_parquet(chosen or parquets)
        jsons = sorted(glob.glob(os.path.join(dataset, "**", "*.json*"), recursive=True))
        if jsons:
            return _load_json(jsons)
        raise FileNotFoundError(f"目录 {dataset} 下没找到 *.parquet / *.json / *.jsonl")

    # HF repo（无 config）
    return _dataset_to_list(load_dataset(dataset, split=split))
