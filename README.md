# Strokeprint

Check a handwritten signature against **three independent genuine signings** from one
writer. The local app returns **Same**, **Different** or **Not sure**. It requests a
retake for unsuitable pictures, inconsistent references or a likely repeated photograph.

[Research paper](report/strokeprint.pdf) · [LaTeX](report/strokeprint.tex) · [CPU model and results](https://github.com/moatasem-aboubakr/strokeprint/releases/tag/v0.3.0)

**Research prototype.** After reference screening, the frozen model accepted
28.71% of genuine internal attempts and 0.40% of targeted forgeries. Chinese
targeted acceptance reached **5.92%**, above the 1% goal. Arabic genuine
acceptance fell from 26.83% to 6.14% when photo failures counted. See the
paper for deferrals, enrollment failures, intervals and protocol differences.


## Run locally

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and [GitHub CLI](https://cli.github.com/).
From a clean checkout of `v0.3.0`, download the matching CPU bundle. The lock records
the SHA-256 digests used for evaluation. Keep the files together.

```sh
uv sync --frozen
gh release download v0.3.0 --pattern 'strokeprint-cpu-v0.3.0.zip'
unzip -n strokeprint-cpu-v0.3.0.zip
uv run python -m strokeprint.server --host 127.0.0.1
```

Open [localhost:8000](http://127.0.0.1:8000). Sign three times on blank paper. Leave
a clear margin around the ink in each photo. Use **Start over** to clear the session.
Alternatively, run `docker compose up --build` with the same bundle in `weights/`.

## Reproduce the study

Obtain each collection separately under its own terms. Place the following paths under
`data/raw/`. Keep the original directory structure and case.

| Collection | Relative path |
|---|---|
| [CEDAR](https://cedar.buffalo.edu/signature/) | `cedar/signatures/` |
| [BHSig260](https://digitalcommons.isical.ac.in/conf-articles/776/) | `bhsig260/BHSig260/{Bengali,Hindi}/` |
| [UTSig](https://doi.org/10.1049/iet-bmt.2015.0058) | `utsig/UTSig/` |
| [SigComp2011](https://doi.org/10.1109/ICDAR.2011.294) | `sigcomp2011/Testdata_SigComp2011/SigComp11-Offlinetestset/{Dutch,Chinese}/` |
| [SOHI](https://doi.org/10.17632/mvdb8by7yv.1) | `sohi/SOHI/` |

Use Ahmed Emad eldeen's [Arabic Signature Data, version 1](https://www.kaggle.com/datasets/ahmedemadeldeen/arabic-signature-data)
(Apache 2.0 listing). Save the unmodified ZIP as `data/arabic-v1.zip`. Preparation checks
the release hash and replaces source filenames with indices. The ten publisher test IDs
stay separate. Arabic folder labels identify imitations of unknown skill. The internal
trial key `skilled` denotes the targeted class for compatibility. Arabic results use
`imitation`. UTSig is Persian.

```sh
uv run python -m strokeprint.data
uv run python -m strokeprint.project
uv run python -m strokeprint.calibrate --weights runs/project/best.pth --out runs/frozen
uv run python -m strokeprint.evaluate --bundle runs/frozen
uv run pytest
```

Preparation writes a local manifest, image cache, writer assignments, fixed reference
draws and `data/audit.json`. Training checks these inputs before taking an optimizer step.
The selected fit uses a frozen ImageNet ResNet-18 and trains its projection on CPU.
For the joint fine-tuning comparisons run `uv run python -m strokeprint.train` and
`uv run python -m strokeprint.train --height 224 --name full`. These runs resume from epoch checkpoints. The lock file
uses CPU PyTorch on Linux. For CUDA training use a separate environment with matching
CUDA builds of PyTorch and torchvision. Joint training detects CUDA, MPS or CPU and uses
mixed precision on CUDA. Calibration defaults to CPU for the application.

For the optional validation probes run `uv run python -m strokeprint.screen` and
`uv run --with timm==1.0.32 python -m strokeprint.screen --extra`. Probes download
documented pretrained weights. See the paper for the protocol and seed limitations.

Calibration selects the scoring correction and all decision limits on validation
writers. Evaluation records the frozen configuration, `evaluation.json` and ROC
coordinates in `curves.npz`. Keep the reserve out of model selection. All reported
sets now have published results. A new confirmatory study needs fresh writers.
The test suite uses Chrome for browser tests and a stand-in model if no bundle is
installed. Use a matching local dataset and evaluated bundle for integration tests.

## Limits and privacy

This is a noncommercial research prototype. Scans do not establish phone accuracy,
identity, intent or liveness. A copy check cannot prevent deliberate replay. Avoid
using a verdict alone for legal, financial or access decisions. Run the single-process
server on a trusted machine. It processes uploads in memory and expires idle sessions
after 15 minutes. Report vulnerabilities privately through GitHub Security.

[MIT](LICENSE) covers the code. Data and model terms are separate. Do not publish
private biometric images, caches, raw paths or participant identifiers.
