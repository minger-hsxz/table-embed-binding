# Data notes (preliminary pilots)

All three JSON files are **derived pilot artifacts**, not official upstream
releases. They exist so others can inspect and re-run the *preliminary*
experiments described in `docs/pilot_notes.md`.

| File | Role | Approx. size |
| --- | --- | ---: |
| `nq_binding_pilot.json` | 150 train + 100 eval NQ-Tables short windows with column / row / table pairs | ~1.2 MB |
| `spider_bird_length_pilot.json` | 12 held-out Spider/BIRD panels × {16,64,128,256} rows | ~1.7 MB |
| `spider_bird_length_train_pilot.json` | Separate Spider/BIRD DBs for the short-vs-long LoRA arm | ~2.2 MB |

## Generation (if you have upstream dumps)

```bash
# NQ short windows
python scripts/prepare_pairs.py \
  --source /path/to/nq_tables/train_tables.jsonl \
  --output data/nq_binding_pilot.json

# Spider/BIRD length panels (eval)
python scripts/prepare_long_pairs.py \
  --spider /path/to/Spider/all_database_csv \
  --bird /path/to/BIRD/all_database_csv \
  --output data/spider_bird_length_pilot.json

# Spider/BIRD training panels (through 128 rows)
python scripts/prepare_long_pairs.py \
  --spider /path/to/Spider/all_database_csv \
  --bird /path/to/BIRD/all_database_csv \
  --training \
  --exclude-panel data/spider_bird_length_pilot.json \
  --output data/spider_bird_length_train_pilot.json
```

Optional `--exclude-index` / `--exclude-pool` flags can block databases that
overlap a retrieval benchmark you plan to evaluate on later.

## Licensing reminder

Redistributing or expanding these files further requires complying with the
original NQ-Tables / Spider / BIRD licenses. This package does **not** grant
rights beyond the derived pilot artifacts needed to reproduce the preliminary
runs.
