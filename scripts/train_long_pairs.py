"""Compare LoRA on matched short and long Spider/BIRD pairs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from peft import LoraConfig, TaskType, get_peft_model
import torch
from transformers import AutoTokenizer

from prepare_long_pairs import DEFAULT_MODEL, db_key
from train_pilot import evaluate, load_base, tokenize_pairs, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--batch-pairs", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU with CUDA_VISIBLE_DEVICES")
    free_gib = torch.cuda.mem_get_info()[0] / 2 ** 30
    if free_gib < 14:
        raise RuntimeError("Only {:.1f} GiB free on the selected GPU".format(free_gib))

    training_bytes, eval_bytes = args.train_data.read_bytes(), args.eval_data.read_bytes()
    training, validation = (
        json.loads(payload)["panels"] for payload in (training_bytes, eval_bytes)
    )
    train_dbs, eval_dbs = (
        {db_key(p["database"]) for p in panels} for panels in (training, validation)
    )
    if train_dbs & eval_dbs:
        raise ValueError("Training and evaluation share source databases")

    source_offsets = Counter()
    short, long = [], []
    for panel in training:
        short.append(panel["levels"]["16"])
        source = panel["source"]
        length = ("64", "128")[source_offsets[source] % 2]
        source_offsets[source] += 1
        long.append(panel["levels"][length])
    training_arms = {"rows_64_128": long, "rows_16": short}
    eval_levels = {
        length: [panel["levels"][length] for panel in validation]
        for length in validation[0]["levels"]
    }
    all_eval = [record for records in eval_levels.values() for record in records]
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        padding_side="left",
        local_files_only=args.local_files_only,
    )
    train_tokens, train_longest = tokenize_pairs(short + long, tokenizer, max_length=4096)
    eval_tokens, eval_longest = tokenize_pairs(all_eval, tokenizer, max_length=8192)

    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    metrics = {
        "config": vars(args),
        "model": args.model,
        "training_sha256": sha256(training_bytes).hexdigest(),
        "evaluation_sha256": sha256(eval_bytes).hexdigest(),
        "train_panels": len(training),
        "train_databases": len(train_dbs),
        "train_lengths": dict(Counter(record["window_rows"] for record in long)),
        "eval_panels": len(validation),
        "longest_training_input": train_longest,
        "longest_eval_input": eval_longest,
        "free_gib_at_start": free_gib,
        "arms": {},
    }

    def save():
        metrics["elapsed_seconds"] = time.monotonic() - started
        metrics["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
        checkpoint = args.output / "metrics.tmp"
        checkpoint.write_text(
            json.dumps(metrics, ensure_ascii=False, default=str, indent=2) + "\n"
        )
        checkpoint.replace(args.output / "metrics.json")

    save()
    for name, records in training_arms.items():
        print(
            "Starting {} on {} panels across {} source DBs".format(
                name, len(records), len(train_dbs)
            ),
            flush=True,
        )
        base = load_base(args.model, local_files_only=args.local_files_only)
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        torch.manual_seed(args.seed)
        config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        model = get_peft_model(base, config, adapter_name="joint", autocast_adapter_dtype=True)
        if {p.dtype for p in model.parameters() if p.requires_grad} != {torch.float32}:
            raise RuntimeError("Expected FP32 LoRA weights")
        arm_dir = args.output / name
        arm_dir.mkdir()
        train_args = argparse.Namespace(**{**vars(args), "output": arm_dir})
        history = train(
            train_args,
            model,
            "joint",
            records,
            train_tokens,
            tokenizer,
            accumulation=args.accumulation,
        )
        metrics["arms"][name] = {
            "history": history,
            "eval": {},
            "padded_training_tokens": sum(step["padded_tokens"] for step in history),
        }
        save()
        for length, group in eval_levels.items():
            result = evaluate(model, group, eval_tokens, tokenizer, batch_pairs=2)
            metrics["arms"][name]["eval"][length] = result
            save()
            print(
                name,
                length,
                {task: stat["both_correct"] for task, stat in result["summary"].items()},
                flush=True,
            )
        del model, base
    print("Completed all training and held-out evaluation.", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
