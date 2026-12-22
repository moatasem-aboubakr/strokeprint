# Strokeprint

Compare one handwritten signature with three independent examples from the same writer.
The app returns **Same**, **Different**, or **Not sure** and asks for a retake when a photo
or reference set is unsuitable.

[Research report (PDF)](report/strokeprint.pdf) · [LaTeX source](report/strokeprint.tex)

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The app needs a matching
`weights/model.pth` and `weights/thresholds.json`. Training data and model weights
are excluded from Git. To create the pair, follow the training steps below.

```sh
uv sync --frozen
uv run python -m strokeprint.server --host 127.0.0.1
```

Open [localhost:8000](http://127.0.0.1:8000). Photograph each signing on plain paper,
with a clear margin around the ink. Use **Start over** to clear the session.
Alternatively, run `docker compose up --build` with the CPU bundle in `weights/`.

## Reproduce the experiment

Obtain the collections under their respective terms. Preserve the archive layout
under `data/raw/` so these directories exist.

| Collection | Directory relative to `data/raw/` |
|---|---|
| CEDAR | `cedar/signatures/` |
| [BHSig260](https://digitalcommons.isical.ac.in/conf-articles/776/) | `bhsig260/BHSig260/{Bengali,Hindi}/` |
| [UTSig](https://doi.org/10.1049/iet-bmt.2015.0058) | `utsig/UTSig/` |
| [SigComp2011](https://doi.org/10.1109/ICDAR.2011.294) | `sigcomp2011/Testdata_SigComp2011/SigComp11-Offlinetestset/Dutch/` |
| [SOHI](https://doi.org/10.17632/mvdb8by7yv.1) | `sohi/SOHI/` |

```sh
uv run python -m strokeprint.data
uv run python -m strokeprint.train
uv run python -m strokeprint.calibrate
uv run python -m strokeprint.evaluate
```

Preparation builds the image cache and writer splits. Training downloads ImageNet
weights and selects `runs/signature/best.pth` on validation writers. Rerun training
to resume an interrupted run. Calibration uses validation data only. Evaluate once
after freezing all choices. Results go to `weights/evaluation.json`.

Run `uv run pytest` for tests. Chrome enables browser tests. Without the private data
and bundle, model-dependent tests skip and the app tests use a stand-in encoder.

## Limits and privacy

The study measures scans. Phone accuracy and resistance to replay attacks remain
unverified. Use the result as a second opinion only. Keep the single-process server
on a trusted machine. Images are processed in memory and idle sessions expire
after 15 minutes. Report vulnerabilities privately through GitHub Security.

[MIT](LICENSE) covers the code. Dataset terms apply separately. Use the trained
model for noncommercial research only. See the report for attribution and limitations.
