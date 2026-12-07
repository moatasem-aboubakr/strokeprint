# Strokeprint

Signature verification from phone photos: a web service that compares a handwritten signature with three reference photos of the same person's signature and answers Same, Different or Not sure. Before it accepts the references it checks that each photo is usable and that the three agree. The model is trained on public signature collections and never on the people it checks. Development runs on an Apple Silicon Mac (PyTorch on `mps`); the container runs on CPU.

- `docs/model.md` is the model card: intended use, data, method, evaluation protocol, results, limitations, licensing.
- `docs/experiments.md` is the engineering record: decisions with their reasons and experiments with their result files. Append to it as you go; work that is not recorded there is lost.
- `docs/architecture.md`, `docs/security.md` and `docs/deployment.md` describe the service; keep them true when the code changes.

## Working on it

- Read `docs/experiments.md` before changing the model, the data pipeline or the thresholds.
- Decide ordinary engineering questions yourself and record them. Ask the owner before changing the product's scope (what it stores, who can use it, what it answers) or the evaluation protocol in `docs/model.md`, before anything that needs their accounts or their signature on a licence, and before installing software outside the project's `.venv`.
- When a check cannot be met, say so with the evidence. Do not change the check to make it pass.

## Rules that protect the results

These are the mistakes that produce wrong numbers without any error message.

- Split by writer, never by image. No writer appears in more than one of train, validation and test. Test writers and the held-out collection have been scored once and are not scored again (`strokeprint.evaluate` refuses).
- One function, `strokeprint/preprocess.py`, turns any image (scan or phone photo) into the model's input. Training, evaluation and the app all call it. Nothing else crops, resizes or normalises signature images. Any byte change to that file changes its hash, which stales the caches and the thresholds: rebuild the caches, check that dataset images come out unchanged, and recalibrate.
- A number goes into the documentation only if a script in this repository wrote it to a file under `results/`, and the text names that file.
- A result better than the published results in `docs/model.md` is a bug or a leak until shown otherwise.
- When preprocessing or augmentation changes, render a contact sheet and look at it before trusting any metric.
- No threshold is typed by hand. Each one is written by `calibrate.py` from validation data into the bundle the app reads.
- `data/` holds other people's signatures. It is never committed, uploaded or sent anywhere, and the app never writes an uploaded photo to disk.

## Code

- Everything in the repository is used by the service, the training and evaluation pipeline, a test, or the documentation's evidence. Delete what is not: unused functions, parameters, flags, files and dependencies.
- No TODOs, stubs, commented-out code, example or demo files, or catch-all modules such as `utils.py`.
- No abstraction with a single user: no base classes, registries, factories or config frameworks. Constants live in one place; `argparse` covers what actually varies between runs.
- Comments say why something non-obvious is done (where a constant comes from, why a workaround exists). No comments that restate the code, no section banners, no generated-by notes, and no emoji anywhere: code, logs, commit messages, docs, UI.
- Handle the errors that really happen at the edges (unreadable upload, no signature found) once, with a message that tells the person what to do. No defensive code for cases that cannot occur.
- Use the domain's words for names: writer, reference, query, genuine, forgery, embedding, score, threshold.
- `ruff format` and `ruff check` are clean. Tests run with `pytest` and cover what can be silently wrong (preprocessing, splits, metrics, reference checks, the API, the page), not trivia.
- Commit logically grouped changes with a one-line message that says what changed.

## Writing

Documentation states what was done and what was measured. No adjectives standing in for numbers (robust, powerful, state-of-the-art), no business claims that are not facts, and no claim the measurements do not support.

## Commands

- Setup: `uv sync --python 3.12`
- Tests: `uv run pytest` (the API tests need `weights/` and `data/`; the server and page tests use the installed model when present and an untrained stand-in otherwise; the page tests need Google Chrome)
- Lint: `uv run ruff format strokeprint tests docs/report/scripts && uv run ruff check strokeprint tests docs/report/scripts`
- Data, in order: `uv run python -m strokeprint.data manifest`, then `cache` (add `--canvas 150 220` for SigNet-S), `audit`, `splits`, `sheets`
- Train: `uv run python -m strokeprint.train --name <run> --backbone resnet34` (resumes from `runs/<run>/last.pth`; wrap long runs in `caffeinate -i`)
- Evaluate on validation writers: `uv run python -m strokeprint.evaluate --weights runs/<run>/best.pth --name <run>`; compare two checkpoints: `--compare <a.pth> <b.pth> --name <name>`
- Calibrate and install a model: `uv run python -m strokeprint.calibrate --weights runs/<run>/best.pth` (`--device cpu --out weights-cpu` for the container bundle)
- Serve: `caffeinate -i uv run python -m strokeprint.server` (prints the address to open on a phone on the same network)
- Container: `docker compose up --build` (needs `weights-cpu/`; see `docs/deployment.md`)
- Measure the server: `uv run python -m strokeprint.bench --name <name>` (writes `results/bench_<name>.json`; `--url` measures a running server)
