# Preliminary pilot notes (Dec 2026)

> **Again: preliminary only.** Single seed, short budgets, narrow templates.
> Do not treat these numbers as a paper-ready result or a green light to scale.

Base model: `Qwen/Qwen3-Embedding-0.6B`  
Hardware for the recorded runs: one RTX 3090  
Adapters released under `adapters/` (joint LoRA, r=8, α=16, `q_proj`/`v_proj`)

## 1) NQ short-window LoRA (150 train / 100 eval tables)

Data: `data/nq_binding_pilot.json`  
Archived summary: `archived_results/qwen3_nq_pilot_fp32_20261212/summary.json`

Both-sides-correct on the 100 held-out tables (percentage points; joint − table-only
bootstrap intervals are in the original lab notes):

| Held-out condition | Frozen | Table-only | Joint |
| --- | ---: | ---: | ---: |
| Value–column swap | 4% | 5% | 47% |
| Value–column + column reorder | 1% | 3% | 35% |
| Same-row value swap | 10% | 9% | 87% |
| Same-row + row reorder | 8% | 12% | 85% |
| Question–table swap | 28% | 31% | 29% |
| Question–table + row reorder | 19% | 32% | 28% |

**Reading:** local binding looks learnable on these short windows; the
question–table arm did **not** clearly beat the table-only control under this
unequal table-batch schedule (joint used 50 table batches vs 150 for
table-only). A fairer equal-table-batch comparison was left for later work.

## 2) Spider/BIRD length stress (frozen vs NQ short adapter)

Data: `data/spider_bird_length_pilot.json`  
Summary: `archived_results/spider_bird_length_screened_20261212/summary.json`

Same evidence cells nested into 16 / 64 / 128 / 256 real background rows.
Counts are **both-correct pair counts out of 12** (tiny N):

| Rows | Frozen col / row / table | Adapter col / row / table |
| ---: | --- | --- |
| 16 | 0 / 0 / 1 | 2 / 4 / 2 |
| 64 | 0 / 0 / 0 | 1 / 0 / 3 |
| 128 | 0 / 0 / 0 | 0 / 2 / 0 |
| 256 | 0 / 0 / 1 | 0 / 2 / 0 |

**Reading:** the NQ short adapter does not cleanly carry over once tables get
long. This motivated a separate short-vs-long Spider/BIRD training arm.

## 3) Short vs long Spider/BIRD LoRA arms

Train data: `data/spider_bird_length_train_pilot.json`  
Adapters: `adapters/spider_bird_16_joint`, `adapters/spider_bird_64_128_joint`  
Summary: `archived_results/spider_bird_train_20261212/summary.json`

Still a tiny panel budget; use only as a length-matched diagnostic.

## 4) Optional natural-question probes (external benchmarks)

TCR-Bench / Real-TCR assets are **not** in this package
([TCR-Bench open release](https://github.com/minger-hsxz/TCR-Bench-Open)).
Scrubbed metric files:

- `archived_results/natural_retrieval_20261212/metrics.json` (max length 4096; many truncations)
- `archived_results/tcr_full_length_20261214/metrics.json` (TCR-Bench full tables)

Under these preliminary settings, the released adapters did **not** produce a
clear, transferable R@1 / DS@1 win over the frozen base. That is part of why
this release is labeled exploratory.

## Reproducing the preliminary NQ pilot

```bash
bash examples/run_nq_pilot.sh
```

See also `examples/eval_length_with_released_adapter.sh`.
