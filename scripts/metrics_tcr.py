"""Lightweight TCR-style R@k / GR@k / DS@1 (no pandas dependency)."""
from __future__ import annotations

import ast


def parse_pred_list(raw_text):
    try:
        pred_list = ast.literal_eval(raw_text)
    except (ValueError, SyntaxError):
        return []
    parsed = []
    for item in pred_list:
        if "::" not in item:
            parsed.append((None, None))
        else:
            db_part, table_part = item.split("::", 1)
            parsed.append((db_part, table_part))
    return parsed


def _summarize(rows, max_k):
    if not rows:
        return {}
    summary = {}
    n = float(len(rows))
    for k in range(1, max_k + 1):
        summary["R@{}".format(k)] = sum(row["R@{}".format(k)] for row in rows) / n
        summary["GR@{}".format(k)] = sum(row["GR@{}".format(k)] for row in rows) / n
    gr1 = summary["GR@1"]
    summary["DS@1"] = summary["R@1"] / gr1 if gr1 > 0 else 0.0
    return summary


def compute_metrics(data, pred_key, max_k=5):
    records = []
    for item in data:
        db_id = item["db_id"]
        target_table = item["highlighted_table"][0]
        group_tables = set(item["all_tables_in_group"])
        group_size = len(group_tables)
        if group_size == 0:
            continue
        parsed = parse_pred_list(item.get(pred_key, "[]"))
        row = {
            "db_id": db_id,
            "target_table": target_table,
            "group_size": group_size,
            "question_type": item.get("question_type", "unknown"),
        }
        target_found_at = None
        for k in range(1, max_k + 1):
            if k - 1 < len(parsed):
                p_db, p_table = parsed[k - 1]
                if p_db == db_id and p_table == target_table:
                    target_found_at = k
            row["R@{}".format(k)] = (
                1.0 if target_found_at is not None and target_found_at <= k else 0.0
            )
        seen_group_hits = 0
        for k in range(1, max_k + 1):
            if k - 1 < len(parsed):
                p_db, p_table = parsed[k - 1]
                if p_db == db_id and p_table in group_tables:
                    seen_group_hits += 1
            denom = min(group_size, k)
            row["GR@{}".format(k)] = seen_group_hits / denom
        records.append(row)

    summary = _summarize(records, max_k)
    by_type = {}
    types = sorted({row["question_type"] for row in records})
    for qtype in types:
        by_type[qtype] = _summarize(
            [row for row in records if row["question_type"] == qtype], max_k
        )
    return records, summary, by_type
