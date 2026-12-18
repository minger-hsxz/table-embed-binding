"""Build nested length controls from relational CSV exports."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import islice
import json
from pathlib import Path
import random
import re
import sys

from transformers import AutoTokenizer

from prepare_pairs import TASKS, build_pairs, clean, value_type

LENGTHS = (16, 64, 128, 256)
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def db_key(name):
    return re.sub("[^a-z0-9]", "", name.casefold())


def usable(cell):
    return bool(value_type(cell)) and len(cell) <= 56 and all(c not in cell for c in '|"')


def sample_table(path, rng, max_rows):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        headers = [clean(cell) for cell in next(reader, [])]
        if len(headers) < 3:
            return None
        data = [
            (i, list(map(clean, row)))
            for i, row in enumerate(islice(reader, 2048), 1)
            if len(row) == len(headers)
        ]
    if len(data) < max_rows:
        return None
    acceptable = []
    for j, header in enumerate(headers):
        if usable(header) and sum(usable(row[j]) for _, row in data) >= max_rows:
            acceptable.append(j)
    for width in range(min(6, len(acceptable)), 2, -1):
        for _ in range(8):
            cols = sorted(rng.sample(acceptable, width))
            selected_headers = [headers[j] for j in cols]
            if len({header.casefold() for header in selected_headers}) != width:
                continue
            rows = [
                (i, [row[j] for j in cols])
                for i, row in data
                if all(usable(row[j]) for j in cols)
            ]
            if len(rows) >= max_rows:
                return selected_headers, rng.sample(rows, max_rows)
    return None


def expand_pairs(core, rows, count):
    ordered = sorted(rows[:count])
    evidence_ids = {key for key, _ in rows[:LENGTHS[0]]}

    def expand(text):
        start = text.find("| ")
        if start < 0:
            return text
        lines = text[start:].splitlines()
        body_start = 2
        body_end = body_start + LENGTHS[0]
        edits = iter(lines[body_start:body_end])
        table_rows = [
            next(edits) if idx in evidence_ids else "| " + " | ".join(row) + " |"
            for idx, row in ordered
        ]
        return text[:start] + "\n".join(lines[:body_start] + table_rows + lines[body_end:])

    return {
        task: {
            "task": task,
            "queries": [expand(text) for text in pair["queries"]],
            "candidates": [expand(text) for text in pair["candidates"]],
        }
        for task, pair in core.items()
    }


def build_panel(path, rng, tokenizer, max_length, lengths):
    table = sample_table(path, rng, lengths[-1])
    if table is None:
        return None
    headers, rows = table
    core_rows = [row for _, row in sorted(rows[:LENGTHS[0]])]
    counts = Counter(cell.casefold() for _, row in rows for cell in row)
    core = build_pairs(headers, core_rows, rng, with_controls=False, anchor_counts=counts)
    if not TASKS.keys() <= core.keys():
        return None

    levels = {}
    for length in lengths:
        pairs = expand_pairs(core, rows, length)
        texts = [
            text
            for pair in pairs.values()
            for field in ("queries", "candidates")
            for text in pair[field]
        ]
        longest = max(map(len, tokenizer(texts, truncation=False)["input_ids"]))
        if longest > max_length:
            return None
        levels[str(length)] = {
            "window_rows": length,
            "max_input_tokens": longest,
            "pairs": pairs,
        }
    return {
        "columns": headers,
        "levels": levels,
        "source_row_numbers_by_inclusion": [i for i, _ in rows],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spider", type=Path, required=True)
    parser.add_argument("--bird", type=Path, required=True)
    parser.add_argument("--exclude-index", type=Path, action="append", default=[])
    parser.add_argument("--exclude-pool", type=Path, action="append", default=[])
    parser.add_argument("--exclude-panel", type=Path, action="append", default=[])
    parser.add_argument(
        "--training",
        action="store_true",
        help="Create three panels per selected DB, through 128 rows",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    blocked = set()
    for path in args.exclude_index:
        blocked.update(db_key(row["db_id"]) for row in json.loads(path.read_text()))
    for path in args.exclude_pool:
        blocked.update(
            db_key(directory.name) for directory in path.iterdir() if directory.is_dir()
        )
    for path in args.exclude_panel:
        blocked.update(
            db_key(panel["database"]) for panel in json.loads(path.read_text())["panels"]
        )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
    )
    rng = random.Random(args.seed)
    lengths = LENGTHS[:-1] if args.training else LENGTHS
    result = {
        "seed": args.seed,
        "lengths": lengths,
        "excluded_db_ids": len(blocked),
        "panels": [],
    }
    selected = set(blocked)
    for name, root in (("Spider", args.spider), ("BIRD", args.bird)):
        found = 0
        files = sorted(root.glob("*/*.csv"))
        rng.shuffle(files)
        for path in files:
            key = db_key(path.parent.name)
            if key in selected or path.stat().st_size < 1024:
                continue
            try:
                panel = build_panel(path, rng, tokenizer, args.max_length, lengths)
                panels = [panel] if panel else []
                if panel and args.training:
                    for _ in range(2):
                        extra = build_panel(path, rng, tokenizer, args.max_length, lengths)
                        if extra:
                            panels.append(extra)
            except (UnicodeError, csv.Error):
                continue
            if panel is None:
                continue
            result["panels"].extend(
                {
                    "source": name,
                    "database": path.parent.name,
                    "file": str(path.relative_to(root)),
                    **entry,
                }
                for entry in panels
            )
            selected.add(key)
            found += 1
            if found >= args.per_source:
                break
        if not found:
            raise ValueError("No qualifying {} CSV exports under {}".format(name, root))
        print("{}: {} independent databases".format(name, found), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
