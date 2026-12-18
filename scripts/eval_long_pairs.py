"""Evaluate the frozen and short-table-adapted encoders at each table length."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from peft import PeftModel
import torch
from transformers import AutoTokenizer

from prepare_long_pairs import DEFAULT_MODEL
from train_pilot import evaluate, load_base, tokenize_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--batch-pairs", type=int, default=2)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU with CUDA_VISIBLE_DEVICES")
    source = args.data.read_bytes()
    dataset = json.loads(source)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        padding_side="left",
        local_files_only=args.local_files_only,
    )
    levels = {
        str(length): [panel["levels"][str(length)] for panel in dataset["panels"]]
        for length in dataset["lengths"]
    }
    tokens, longest = tokenize_pairs(
        [record for records in levels.values() for record in records],
        tokenizer,
        args.max_length,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x"):
        pass
    measurements = {
        "data_sha256": sha256(source).hexdigest(),
        "adapter": str(args.adapter),
        "model": args.model,
        "longest_input": longest,
        "device": torch.cuda.get_device_name(),
        "panels": [
            {"source": panel["source"], "file": panel["file"]}
            for panel in dataset["panels"]
        ],
        "runs": {},
    }
    started = time.monotonic()
    base = load_base(args.model, local_files_only=args.local_files_only)
    for name in ("frozen", "short_table_joint"):
        model = base if name == "frozen" else PeftModel.from_pretrained(base, args.adapter)
        measurements["runs"][name] = {}
        for length, records in levels.items():
            result = evaluate(
                model, records, tokens, tokenizer, batch_pairs=args.batch_pairs
            )
            measurements["runs"][name][length] = result
            measurements["elapsed_seconds"] = time.monotonic() - started
            measurements["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
            temp = args.output.with_suffix(".tmp")
            temp.write_text(json.dumps(measurements, ensure_ascii=False, indent=2) + "\n")
            temp.replace(args.output)
            print(
                name,
                length,
                {
                    task: stats["both_correct"]
                    for task, stats in result["summary"].items()
                },
                flush=True,
            )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
