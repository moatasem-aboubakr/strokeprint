# Contributing

## Setup

```
uv sync --python 3.12
uv run pytest
uv run ruff format strokeprint tests docs/report/scripts && uv run ruff check strokeprint tests docs/report/scripts
```

Tests that need the model bundle (`weights/`) or the training data (`data/`) skip without them.
The server and page tests then run against an untrained stand-in model, as they do in CI; the
page tests drive Google Chrome through Playwright and skip when Chrome is not installed.

## The training pipeline

The data is not part of the repository: each collection has its own licence
(`docs/experiments.md`, Data). With the collections in `data/raw/`:

| Step | Command | Writes |
|---|---|---|
| Manifest | `uv run python -m strokeprint.data manifest` | `data/manifest.csv`, `results/manifest_summary.json` |
| Canonical images | `uv run python -m strokeprint.data cache` | `data/cache/224x448/` |
| Audit | `uv run python -m strokeprint.data audit` | `results/audit.json` |
| Writer splits and trials | `uv run python -m strokeprint.data splits` | `data/splits.json`, `data/trials.json` |
| Training | `uv run python -m strokeprint.train --name <run> --backbone resnet34` | `runs/<run>/`, `results/train_<run>.json` |
| Validation | `uv run python -m strokeprint.evaluate --weights runs/<run>/best.pth --name <run>` | `results/eval_<run>_val.json` |
| Calibration | `uv run python -m strokeprint.calibrate --weights runs/<run>/best.pth` | `weights/`, `results/calibration.json` |
| Server benchmark | `uv run python -m strokeprint.bench --name <name>` | `results/bench_<name>.json` |

Test writers and the held-out collection have been scored once (`results/eval_final_test.json`,
`results/eval_final_heldout.json`); `strokeprint.evaluate` refuses to score them again, because a
second look would let their results steer the next change.

## Standards

- One function, `strokeprint/preprocess.py`, makes the model's input from any image. A change to
  it changes its hash, which stales the caches and every threshold: rebuild the caches, confirm
  that dataset images come out unchanged (or retrain), and recalibrate.
- Thresholds come from `calibrate.py` and data, never from a hand-typed constant.
- A number in the documentation names the file under `results/` that a script wrote it to.
- Comments say why, not what. No TODOs, no dead code, no catch-all modules.
- `ruff format` and `ruff check` are clean, and tests cover what can be silently wrong.

`CLAUDE.md` states the same rules for AI coding assistants.
