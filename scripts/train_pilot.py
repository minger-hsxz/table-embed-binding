"""Run a single-GPU Qwen3 embedding LoRA pilot and paired evaluation."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time

from peft import LoraConfig, TaskType, get_peft_model
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from embedding_utils import last_token_pool
from prepare_pairs import TASKS

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def tokenize_pairs(records, tokenizer, max_length):
    texts = list(dict.fromkeys(
        text
        for record in records
        for pair in record["pairs"].values()
        for field in ("queries", "candidates")
        for text in pair[field]
    ))
    tokens = tokenizer(texts, truncation=False)["input_ids"]
    longest = max(map(len, tokens))
    if longest > max_length:
        raise ValueError("Longest input has {} tokens and exceeds {}".format(longest, max_length))
    return dict(zip(texts, tokens)), longest


def encode(model, texts, tokens, tokenizer):
    batch = tokenizer.pad(
        {"input_ids": [tokens[text] for text in texts]},
        padding=True,
        return_tensors="pt",
    ).to("cuda")
    states = model(**batch, use_cache=False).last_hidden_state
    vectors = F.normalize(last_token_pool(states, batch["attention_mask"]).float(), dim=-1)
    return vectors, int(batch["input_ids"].numel())


def margins(model, items, tokens, tokenizer):
    queries = [text for item in items for text in item["queries"]]
    candidates = [text for item in items for text in item["candidates"]]
    query_vecs, query_tokens = encode(model, queries, tokens, tokenizer)
    candidate_vecs, candidate_tokens = encode(model, candidates, tokens, tokenizer)
    scores = (
        query_vecs.reshape(len(items), 2, -1)
        @ candidate_vecs.reshape(len(items), 2, -1).transpose(1, 2)
    )
    return (
        torch.stack((scores[:, 0, 0] - scores[:, 0, 1], scores[:, 1, 1] - scores[:, 1, 0]), dim=1),
        query_tokens + candidate_tokens,
    )


@torch.inference_mode()
def evaluate(model, records, tokens, tokenizer, batch_pairs=8):
    model.eval()
    measurements = {}
    for task in records[0]["pairs"]:
        results = []
        for offset in range(0, len(records), batch_pairs):
            batch = records[offset:offset + batch_pairs]
            values, _ = margins(model, [record["pairs"][task] for record in batch], tokens, tokenizer)
            results.extend(values.tolist())
        measurements[task] = results

    summary = {}
    for task, values in measurements.items():
        n = len(values)
        summary[task] = {
            "pairs": n,
            "first_accuracy": sum(first > 0 for first, _ in values) / n,
            "second_accuracy": sum(second > 0 for _, second in values) / n,
            "both_correct": sum(first > 0 and second > 0 for first, second in values) / n,
            "mean_margin": sum(first + second for first, second in values) / (2 * n),
        }
        if task.endswith("_reorder"):
            base_task = task[:-len("_reorder")]
            old = measurements[base_task]
            baseline_hits = sum(x > 0 for pair in old for x in pair)
            kept = sum(x > 0 and y > 0 for a, b in zip(old, values) for x, y in zip(a, b))
            summary[task]["retention_given_original_correct"] = (
                kept / baseline_hits if baseline_hits else None
            )
    return {"summary": summary, "margins": measurements}


def train(args, model, task_mode, records, tokens, tokenizer, accumulation=1):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    streams = {task: random.Random(args.seed + i) for i, task in enumerate(TASKS)}
    history = []
    model.train()
    for step in range(args.steps):
        task = ("table", "column", "row")[step % 3] if task_mode == "joint" else "table"
        optimizer.zero_grad(set_to_none=True)
        step_loss, padded_tokens = 0.0, 0
        for _ in range(accumulation):
            batch = streams[task].sample(records, args.batch_pairs)
            items = [record["pairs"][task] for record in batch]
            values, tokens_used = margins(model, items, tokens, tokenizer)
            loss = F.softplus(-values / args.temperature).mean() / accumulation
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss at {} step {}".format(task_mode, step + 1))
            loss.backward()
            step_loss += loss.item()
            padded_tokens += tokens_used
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({
            "step": step + 1,
            "task": task,
            "loss": step_loss,
            "padded_tokens": padded_tokens,
        })
        if step == 0 or (step + 1) % 30 == 0:
            print(task_mode, history[-1], flush=True)
    model.save_pretrained(args.output / task_mode, selected_adapters=[task_mode])
    return history


def load_base(path, local_files_only=False):
    return AutoModel.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
    ).to("cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-pairs", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=448)
    parser.add_argument("--min-free-gib", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download the base model; require a local/HF cache hit.",
    )
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU with CUDA_VISIBLE_DEVICES")
    free_gib = torch.cuda.mem_get_info()[0] / 2 ** 30
    if free_gib < args.min_free_gib:
        raise RuntimeError("Only {:.1f} GiB free on the selected GPU".format(free_gib))
    payload = args.data.read_bytes()
    dataset = json.loads(payload)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        padding_side="left",
        local_files_only=args.local_files_only,
    )
    tokens, longest = tokenize_pairs(dataset["train"] + dataset["eval"], tokenizer, args.max_length)
    base = load_base(args.model, local_files_only=args.local_files_only)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    scores = {
        "config": vars(args),
        "data_sha256": sha256(payload).hexdigest(),
        "longest_input": longest,
        "device": torch.cuda.get_device_name(),
        "free_gib_at_start": free_gib,
        "eval_source_ids": [record["source_id"] for record in dataset["eval"]],
        "runs": {},
    }

    def save():
        scores["elapsed_seconds"] = time.monotonic() - started
        scores["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        scores["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
        out = args.output / "metrics.json"
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(scores, default=str, ensure_ascii=False, indent=2) + "\n")
        temp.replace(out)

    scores["runs"]["frozen"] = evaluate(base, dataset["eval"], tokens, tokenizer)
    save()
    print("frozen", scores["runs"]["frozen"]["summary"], flush=True)
    adapter = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    for name in ("table_only", "joint"):
        if name == "joint":
            base = load_base(args.model, local_files_only=args.local_files_only)
        torch.manual_seed(args.seed)
        model = get_peft_model(base, adapter, adapter_name=name, autocast_adapter_dtype=True)
        dtype = {str(p.dtype) for p in model.parameters() if p.requires_grad}
        if dtype != {"torch.float32"}:
            raise RuntimeError("Expected FP32 LoRA weights, found {}".format(dtype))
        history = train(args, model, name, dataset["train"], tokens, tokenizer)
        result = evaluate(model, dataset["eval"], tokens, tokenizer)
        training = defaultdict(lambda: {"steps": 0, "padded_tokens": 0})
        for step in history:
            task = training[step["task"]]
            task["steps"] += 1
            task["padded_tokens"] += step["padded_tokens"]
        scores["runs"][name] = {
            **result,
            "history": history,
            "training": dict(training),
            "adapter_dtype": next(iter(dtype)),
        }
        save()
        print(name, result["summary"], flush=True)
        del model, base


if __name__ == "__main__":
    # Allow `python scripts/train_pilot.py` from the package root or scripts/.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
