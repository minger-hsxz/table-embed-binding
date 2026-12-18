"""Build counterfactual binding pairs from the NQ-Tables training export."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random
import re

TASKS = {
    "column": "Identify the column containing the given cell value.",
    "row": "Identify the requested value in the same row as the anchor.",
    "table": "Retrieve the table that can answer the question.",
}


def clean(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def value_type(value):
    if re.fullmatch(r"[+-]?\d[\d,.]*%?", value):
        return "number"
    if re.fullmatch(r"\d{1,4}[:-]\d[\d:/-]*", value):
        return "date_or_time"
    return "text" if any(char.isalpha() for char in value) else None


def table_text(headers, rows):
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [headers, ["---"] * len(headers), *rows]
    )


def pair(task, queries, candidates):
    return {
        "task": task,
        "queries": [f"Instruct: {TASKS[task]}\nQuery:{query}" for query in queries],
        "candidates": candidates,
    }


def permutation(size, rng):
    order = list(range(size))
    while order == list(range(size)):
        rng.shuffle(order)
    return order


def build_pairs(headers, rows, rng, with_controls, anchor_counts=None):
    surface = table_text(headers, rows)
    counts = anchor_counts
    if counts is None:
        counts = Counter(cell.casefold() for row in rows for cell in row)
    anchors = [(i, j) for i, row in enumerate(rows) for j, cell in enumerate(row)
               if counts[cell.casefold()] == 1]
    rng.shuffle(anchors)
    output = {}
    for i, j in anchors:
        anchor = rows[i][j]
        for k, other in enumerate(rows[i]):
            if j == k or value_type(anchor) != value_type(other):
                continue
            swapped = [row.copy() for row in rows]
            swapped[i][j], swapped[i][k] = swapped[i][k], swapped[i][j]
            prompt = f'\nWhich column contains the value "{anchor}"?'
            output["column"] = pair("column", [surface + prompt, table_text(headers, swapped) + prompt],
                                    [headers[j], headers[k]])
            if with_controls:
                order = permutation(len(headers), rng)
                shuffled = lambda grid: table_text(
                    [headers[c] for c in order], [[row[c] for c in order] for row in grid])
                output["column_reorder"] = pair(
                    "column", [shuffled(rows) + prompt, shuffled(swapped) + prompt], [headers[j], headers[k]])
            break
        if "column" in output:
            break
    for i, j in anchors:
        anchor = rows[i][j]
        alternatives = [(r, k) for r in range(len(rows)) if r != i
                        for k in range(len(headers)) if k != j and
                        rows[i][k].casefold() != rows[r][k].casefold() and
                        value_type(rows[i][k]) == value_type(rows[r][k])]
        if not alternatives:
            continue
        r, k = rng.choice(alternatives)
        first, second = rows[i][k], rows[r][k]
        swapped = [row.copy() for row in rows]
        swapped[i][k], swapped[r][k] = swapped[r][k], swapped[i][k]
        negative_surface = table_text(headers, swapped)
        prompt = f'\nWhat is "{headers[k]}" in the row containing "{anchor}"?'
        output["row"] = pair("row", [surface + prompt, negative_surface + prompt], [first, second])
        answer_col = rng.choice([c for c in range(len(headers)) if c not in (j, k)])
        questions = [
            f'What is "{headers[answer_col]}" where "{headers[j]}" is "{anchor}" and "{headers[k]}" is "{v}"?'
            for v in (first, second)
        ]
        # Execute both predicates against both candidate tables.
        def answers(grid, value):
            return [row[answer_col] for row in grid
                    if row[j].casefold() == anchor.casefold() and row[k].casefold() == value.casefold()]

        expected = [rows[i][answer_col]]
        if [answers(grid, value) for grid in (rows, swapped) for value in (first, second)] != [
            expected, [], [], expected
        ]:
            raise ValueError("Counterfactual gives an unexpected answer")
        output["table"] = pair("table", questions, [surface, negative_surface])
        if with_controls:
            order = permutation(len(rows), rng)
            reordered = [table_text(headers, [grid[n] for n in order]) for grid in (rows, swapped)]
            output["row_reorder"] = pair("row", [text + prompt for text in reordered], [first, second])
            output["table_reorder"] = pair("table", questions, reordered)
        break
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-tables", type=int, default=150)
    parser.add_argument("--eval-tables", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    with args.source.open() as source:
        tables = [json.loads(line) for line in source if line.strip()]
    rng.shuffle(tables)
    titles, content = set(), set()
    splits = {"train": [], "eval": []}
    for table in tables:
        title = clean(table["title"]).casefold()
        headers = [clean(value) for value in table["headers"]]
        if not title or title in titles or not 3 <= len(headers) <= 6:
            continue
        if len(set(h.casefold() for h in headers)) != len(headers):
            continue
        if len(table["rows"]) < 3:
            continue
        window_size = min(5, len(table["rows"]))
        start = rng.randrange(len(table["rows"]) - window_size + 1)
        rows = [[clean(value) for value in row] for row in table["rows"][start:start + window_size]]
        if any(len(row) != len(headers) for row in rows):
            continue
        if any(not value_type(cell) or len(cell) > 32 or any(c in cell for c in '|"')
               for cell in [*headers, *(c for row in rows for c in row)]):
            continue
        if len(table_text(headers, rows)) > 700:
            continue
        order = sorted(range(len(headers)), key=lambda j: headers[j].casefold())
        fingerprint = (
            tuple(headers[j].casefold() for j in order),
            tuple(sorted(tuple(row[j].casefold() for j in order) for row in rows)),
        )
        if fingerprint in content:
            continue
        split = "eval" if len(splits["eval"]) < args.eval_tables else "train"
        pairs = build_pairs(headers, rows, rng, with_controls=split == "eval")
        if not TASKS.keys() <= pairs.keys():
            continue
        titles.add(title)
        content.add(fingerprint)
        splits[split].append({"source_id": table["table_id"], "title": title, "window_start": start, "window_rows": window_size, "pairs": pairs})
        if len(splits["train"]) == args.train_tables:
            break
    sizes = {split: len(records) for split, records in splits.items()}
    if sizes != {"train": args.train_tables, "eval": args.eval_tables}:
        raise ValueError(f"Insufficient qualifying source tables: {sizes}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"seed": args.seed, **splits}, ensure_ascii=False) + "\n")
    print(sizes, flush=True)


if __name__ == "__main__":
    main()
