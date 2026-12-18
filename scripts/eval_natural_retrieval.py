"""Evaluate natural questions against an external table-retrieval benchmark pool.

This script is optional. TCR-Bench / Real-TCR assets are NOT redistributed here;
pass local paths via CLI flags if you have access to them.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

from peft import PeftModel
import torch
from transformers import AutoTokenizer

from metrics_tcr import compute_metrics
from prepare_long_pairs import DEFAULT_MODEL
from prepare_pairs import TASKS, table_text
from train_pilot import encode, load_base


def load_table(item, root):
    if "table_data" in item:
        header, *rows = item["table_data"]
    else:
        path = root / item["db_id"] / (item["table_path"] + ".csv")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header, *rows = reader
    cells = [
        [
            " ".join(str(value).split()).replace("|", "\\|") if value is not None else ""
            for value in row
        ]
        for row in [header, *rows]
    ]
    return table_text(cells[0], cells[1:])


def prepare(tokenizer, max_length, index, pool, questions):
    tables = json.loads(index.read_text())
    random.Random(42).shuffle(tables)
    labels = ["{}::{}".format(item["db_id"], item["table_path"]) for item in tables]
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate table IDs in {}".format(index))
    queries = json.loads(questions.read_text())
    gold = [
        "{}::{}".format(item["db_id"], item["highlighted_table"][0]) for item in queries
    ]
    if not set(gold) <= set(labels):
        raise ValueError("Missing gold tables in {}".format(index))

    documents = [load_table(item, pool) for item in tables]
    prompts = [
        "Instruct: {}\nQuery:{}".format(TASKS["table"], item["question"])
        for item in queries
    ]
    doc_ids = tokenizer(documents, truncation=False)["input_ids"]
    query_ids = tokenizer(prompts, truncation=False)["input_ids"]
    if max_length is not None and any(len(ids) > max_length for ids in query_ids):
        raise ValueError("Question exceeds context budget in {}".format(questions))
    limited = set()
    if max_length is not None:
        limited = {
            label for label, ids in zip(labels, doc_ids) if len(ids) > max_length
        }
        doc_ids = [ids[:max_length] for ids in doc_ids]
    return {
        "labels": labels,
        "queries": queries,
        "table_tokens": doc_ids,
        "query_tokens": query_ids,
        "coverage": {
            "tables": len(labels),
            "questions": len(queries),
            "longest_table_tokens": max(map(len, doc_ids)),
            "truncated_tables": len(limited),
            "questions_with_truncated_gold": sum(label in limited for label in gold),
        },
    }


def embeddings(model, payload, tokenizer, log_first_batch=False):
    ids = dict(enumerate(payload))
    order = sorted(ids, key=lambda key: len(ids[key]), reverse=True)
    vectors = {}
    offset = 0
    while offset < len(order):
        longest = len(ids[order[offset]])
        width = min(32, max(1, 16384 // longest))
        batch = order[offset:offset + width]
        encoded, _ = encode(model, batch, ids, tokenizer)
        if offset == 0 and log_first_batch:
            print("Encoded longest table ({:,} tokens)".format(longest), flush=True)
        vectors.update(zip(batch, encoded))
        offset += len(batch)
    return torch.stack([vectors[i] for i in ids])


@torch.inference_mode()
def retrieve(model, data, tokenizer):
    documents = embeddings(model, data["table_tokens"], tokenizer, log_first_batch=True)
    queries = embeddings(model, data["query_tokens"], tokenizer)
    similarities = queries @ documents.T
    ranks = torch.argsort(similarities, descending=True, stable=True).cpu().tolist()
    predictions = [
        {
            **question,
            "output_text": repr([data["labels"][i] for i in rank[:10]]),
        }
        for question, rank in zip(data["queries"], ranks)
    ]
    _, summary, _ = compute_metrics(predictions, "output_text", max_k=5)
    return predictions, {
        key: float(summary[key]) for key in ("R@1", "GR@1", "DS@1", "R@5")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", action="append", default=[], metavar="NAME=LOCAL_PATH")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tables-index", type=Path, required=True)
    parser.add_argument("--tables-pool", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--benchmark-name", default="custom")
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device")
    if torch.cuda.mem_get_info()[0] < 8 * 2 ** 30:
        raise RuntimeError("Expected at least 8 GiB of free GPU memory")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        padding_side="left",
        local_files_only=args.local_files_only,
    )
    prepared = prepare(
        tokenizer,
        args.max_length,
        args.tables_index,
        args.tables_pool,
        args.questions,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "model": args.model,
        "max_length": {args.benchmark_name: args.max_length},
        "coverage": {args.benchmark_name: prepared["coverage"]},
        "runs": {},
    }
    print(result["coverage"], flush=True)
    started = time.monotonic()
    runs = {"frozen": None}
    runs.update(dict(value.split("=", 1) for value in args.adapter))
    base = load_base(args.model, local_files_only=args.local_files_only).eval()
    model = None
    for name, adapter in runs.items():
        if adapter:
            if model is None:
                model = PeftModel.from_pretrained(base, adapter, adapter_name=name).eval()
            else:
                model.load_adapter(adapter, adapter_name=name)
                model.set_adapter(name)
            encoder = model
        else:
            encoder = base
        result["runs"][name] = {"adapter": adapter, "benchmarks": {}}
        print("Running {} on {}".format(name, args.benchmark_name), flush=True)
        predictions, summary = retrieve(encoder, prepared, tokenizer)
        (
            args.output / "{}_{}.json".format(name, args.benchmark_name)
        ).write_text(json.dumps(predictions, ensure_ascii=False))
        result["runs"][name]["benchmarks"][args.benchmark_name] = summary
        result["elapsed_seconds"] = time.monotonic() - started
        temp = args.output / "metrics.tmp"
        temp.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n"
        )
        temp.replace(args.output / "metrics.json")
        print(name, args.benchmark_name, summary, flush=True)
    print("Completed natural question retrieval.", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
