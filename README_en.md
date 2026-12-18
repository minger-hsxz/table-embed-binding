# table-embed-binding (preliminary release)

[中文 README](README.md)

> **Status: exploratory idea + preliminary single-GPU pilots only.**  
> This package shares an early research sketch and the first small-scale
> experiments around teaching table embeddings to care about **row–column
> bindings**. It is **not** a finished method, not a training roadmap, and not a
> claim that structural binding supervision solves table retrieval.

## Principle (short)

Two tables can share the same headers and nearly the same cells, yet answer
different questions if **which values sit on the same row** changes. We call
that structure a **row–column binding**.

The idea is simple. Pick a value that appears only once, then deliberately
change its ownership (swap it with another cell in the same row, or swap two
values inside one column across rows). The table still contains the same words;
the correct relations change. Ask the embedding to rank the new correct side:

1. Which column should this value match now?
2. What is the other field in the same row now?
3. (If it transfers) When a natural-language question retrieves a **pre-encoded
   whole table**, the ownership-broken table should rank lower.

Longer intuition: [`docs/idea.md`](docs/idea.md).  
Pilot numbers: [`docs/pilot_notes.md`](docs/pilot_notes.md).

Related benchmark: **[TCR-Bench](https://github.com/minger-hsxz/TCR-Bench-Open)**.

## What shipped

```text
data/                     # derived pilot pair files (see DATA.md)
scripts/                  # pair construction + LoRA train/eval
adapters/                 # three small joint LoRA adapters from the pilots
archived_results/         # scrubbed metric summaries from Dec 2026 runs
docs/                     # idea + pilot notes (not a full experiment plan)
examples/                 # example launch commands
```

**Not included:** a full training/evaluation *scheme*, TCR-Bench / Real-TCR
corpora, or upstream NQ-Tables / Spider / BIRD dumps. Optional natural-question
evaluation needs your own benchmark paths
(`scripts/eval_natural_retrieval.py`); for TCR-Bench assets see the link above.

## Setup

Python **3.9+**, one CUDA GPU for the LoRA pilots.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Default base model: `Qwen/Qwen3-Embedding-0.6B`  
(override with `--model /path/to/local/checkpoint` and optionally `--local-files-only`).

## Quickstart (re-run the NQ short-table pilot)

```bash
bash examples/run_nq_pilot.sh
```

Or:

```bash
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false \
python scripts/train_pilot.py \
  --data data/nq_binding_pilot.json \
  --output outputs/nq_pilot_rerun
```

Evaluate a released adapter on the Spider/BIRD length panel:

```bash
bash examples/eval_length_with_released_adapter.sh
```

## Preliminary takeaway (do not over-read)

On NQ held-out short windows, a tiny joint LoRA moved **local** binding pair
accuracy a lot, while **question–table** pairing stayed near the table-only
control. Length controls and natural TCR-Bench probes did **not** show a clean
transferable win. See `docs/pilot_notes.md`.

## License

- Code: MIT (`LICENSE`)
- Derived pilot JSON under `data/`: see `DATA.md` / `NOTICE` (respect upstream
  NQ-Tables / Spider / BIRD terms).

## Citation

If you use these pilot artifacts, please cite **[TCR-Bench](https://github.com/minger-hsxz/TCR-Bench-Open)**
where relevant, and note that **this binding package itself is only a
preliminary exploration**.
