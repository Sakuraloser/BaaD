"""Convert the official DAPO shard to deduplicated BaaS question records."""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


PREFIX = ("Solve the following math problem step by step. The last line of your response "
          "should be of the form Answer: $Answer (without quotes) where $Answer is the "
          "answer to the problem.")
SUFFIX = 'Remember to put your answer on its own line after "Answer:".'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("source and output must be different files")
    answers = {}
    source = pq.ParquetFile(args.source)
    for batch in source.iter_batches(batch_size=8192, columns=["prompt", "reward_model"]):
        for row in batch.to_pylist():
            messages = row["prompt"]
            if len(messages) != 1 or messages[0]["role"] != "user":
                raise ValueError("Expected one user prompt per DAPO record")
            question = messages[0]["content"].strip().removeprefix(PREFIX).removesuffix(SUFFIX).strip()
            gold = row["reward_model"]["ground_truth"]
            if not question or gold is None or not str(gold).strip():
                raise ValueError("Missing DAPO question or ground truth")
            answers.setdefault(question, set()).add(str(gold).strip())
    records = [
        {"id": "dapo-" + hashlib.sha256(q.encode()).hexdigest(), "question": q,
         "answer": next(iter(values))}
        for q, values in sorted(answers.items()) if len(values) == 1
    ]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        pq.write_table(pa.Table.from_pylist(records), temp_path)
        os.replace(temp_path, args.output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Prepared {len(records)} questions; excluded {len(answers) - len(records)} conflicting questions")


if __name__ == "__main__":
    main()
