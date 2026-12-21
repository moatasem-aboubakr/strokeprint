# Strokeprint

**Signature verification from phone photos.** Strokeprint compares a handwritten signature with
three reference signatures of the same person and answers **Same signature**, **Different
signature** or **Not sure. Sign again**. Before it compares anything, it checks that each photo
is usable and that the three references agree with each other.

The model is writer-independent: it was trained on public signature collections in four scripts
(Latin, Bengali, Devanagari, Persian), tested on a fifth never used in development (Assamese),
and never trained on the people it checks, so there is no enrolment and nothing to store. It runs on a
Mac's GPU for phones on the same network, or on CPU in a container.

<p align="center">
  <img src="docs/images/phone-same.png" width="250" alt="Strokeprint on a phone: three accepted references and the answer Same signature">
  &nbsp;
  <img src="docs/images/desktop-same.png" width="560" alt="Strokeprint in a desktop browser: the three references side by side above the answer">
</p>

<sub>The signatures in these screenshots are synthetic, written in a script font. No signature
from the training data appears in this repository.</sub>

## Features

- **Three answers, not two.** Two thresholds calibrated on held-back writers split the score into
  Same, Not sure and Different. Accepting a forgery is the costlier mistake, so Same is held to a
  2% skilled-forgery acceptance target with a margin for sampling; the band below asks for a new
  signing instead of guessing.
- **Input checks with instructions.** A photo that is cut off, shows the edge of the paper, or is
  too small, blurry or faint is refused with what to do about it. References that disagree, or
  that are more alike than two different signings of one writer ever were in calibration (likely
  one signing photographed twice), are named for a retake.
- **What the model sees is shown.** Every photo is cleaned to a black-and-white ink image, and
  that image is what appears on screen and what is compared.
- **Nothing is stored.** Photos are processed in memory. Each visitor's references live in a
  session that ends with Start over, after 15 idle minutes, when the server is full and it is the
  oldest idle one, or when the server restarts. No accounts, no database, no files.
- **Hardened service.** Session tokens, cross-site request protection, a strict Content Security
  Policy, upload size, pixel and format limits, a bounded processing queue, and a non-root,
  read-only container ([security](docs/security.md)).

## Accuracy

Measured on writers the model never saw during development, scored once after every threshold
was frozen, with 95% intervals from resampling writers. All figures are on flatbed scans; phone
photos have not been evaluated yet ([model card](docs/model.md)).

Equal error rate, three references (`results/evaluation/eval_final_test.json`, `results/evaluation/eval_final_heldout.json`):

| Collection | Writers | Skilled forgeries | Random forgeries |
|---|---|---|---|
| BHSig-Bengali | 20 | 0.058 [0.028, 0.092] | 0.038 |
| BHSig-Hindi | 32 | 0.076 [0.041, 0.109] | 0.040 |
| CEDAR | 11 | 0.116 [0.063, 0.164] | 0.026 |
| SigComp2011 Dutch | 10 | 0.159 [0.108, 0.209] | 0.012 |
| UTSig (Persian) | 23 | 0.199 [0.159, 0.228] | 0.027 |
| SOHI (Assamese), never used in development | 123 | 0.177 [0.159, 0.196] | 0.035 |

What the service answers at its operating point on test writers, over the reference triples it
accepts (95.7% of draws pass the agreement check), pooled with each collection weighted equally
(`results/evaluation/eval_final_test.json`, `passing_triples`):

| Query | Same | Not sure | Different |
|---|---|---|---|
| Genuine signature | 0.547 | 0.426 | 0.027 |
| Skilled forgery | 0.022 | 0.394 | 0.585 |
| Random forgery | 0.0003 | 0.028 | 0.972 |

All four candidate thresholds (0.1%, 0.5%, 1%, 2%) were frozen before test writers were scored;
the choice of 2% among them was made afterwards, by a rule on validation writers that did not
use the test figures. On the collection never used in development, 3.9% of skilled-forgery
attempts were accepted, above the 2% target. The model card sets these figures against published results and lists every
limitation; the experiments behind them are in the [engineering record](docs/experiments.md).

## How it works

```mermaid
flowchart LR
  photo["Photo<br/>JPEG, PNG or HEIC"] --> pre["Clean to an<br/>ink image"]
  pre --> checks{"Photo checks"}
  checks -- refused --> retake["What to retake"]
  checks -- usable --> net["ResNet-34<br/>embedding"]
  net --> score["Score against<br/>three references"]
  score --> answer["Same / Not sure /<br/>Different"]
```

One function turns every image, training scan or phone photo, into a white ink mask on an exactly
zero background, so the model compares handwriting rather than paper, pen or lighting. A
ResNet-34 trained with triplet loss maps it to a 256-dimensional vector. The score is the
query's mean similarity to the three references minus half the references' similarity to each
other, so a person who signs inconsistently is not held to the bar of one who signs like a stamp.
Calibration writes every threshold from held-back writers into a bundle that also records the
hashes of the model and the preprocessing, and the service refuses a bundle that does not match.
Details: [architecture](docs/architecture.md), [model card](docs/model.md).

## Performance

Measured with `python -m strokeprint.bench` on synthetic 12 MP and 48 MP phone photos, two runs
each (`results/benchmarks/bench_strokeprint_mac_run1.json`, `results/benchmarks/bench_strokeprint_mac_run2.json`, `results/benchmarks/bench_container.json`):

| | Apple M5, GPU | Container, 4 CPU cores |
|---|---|---|
| 12 MP JPEG, median time to answer | 0.21 s / 0.20 s | 0.40 s |
| 12 MP HEIC | 0.87 s / 0.78 s | 1.10 s |
| 48 MP JPEG | 0.30 s / 0.28 s | 0.63 s |
| Photos answered per second, 8 pages at once | 4.96 / 4.93 | 2.31 |

Photos are processed one at a time per server process; the page and health checks keep
answering meanwhile. Memory stays bounded over 150 consecutive photos.

## Quick start

The trained model bundle is not part of this repository ([licensing](#licence-and-attribution)).
With a bundle in `weights/`, on a Mac:

```
uv sync --python 3.12
caffeinate -i uv run python -m strokeprint.server
```

The server prints the address to open on a phone on the same network. In a container, on CPU,
with a CPU-calibrated bundle in `weights-cpu/`:

```
docker compose up --build
```

Then open `http://127.0.0.1:8000`. Production setup, TLS, sizing and operations:
[deployment guide](docs/deployment.md).

## API

The page uses a small JSON API that other clients can use too: start a session, send three
reference photos, send the photo to check.

```
token=$(curl -s -X POST -H "X-Session: new" http://127.0.0.1:8000/api/reset | jq -r .token)
for n in 1 2 3; do
  curl -s -X POST -H "X-Session: $token" --data-binary @reference$n.jpg http://127.0.0.1:8000/api/reference/$n
done
curl -s -X POST -H "X-Session: $token" --data-binary @query.jpg http://127.0.0.1:8000/api/check
```

Every call, reply and error: [API reference](docs/api.md).

## Documentation

| Document | Contents |
|---|---|
| [Model card](docs/model.md) | Intended use, data, method, evaluation protocol, results, limitations, licensing |
| [Architecture](docs/architecture.md) | Components, request flow, concurrency, design decisions |
| [API reference](docs/api.md) | Endpoints, sessions, replies and errors |
| [Security and privacy](docs/security.md) | Threat model, controls and the tests that check them, residual risks |
| [Deployment](docs/deployment.md) | Model bundles, container, TLS proxy, operations, checklist |
| [Engineering record](docs/experiments.md) | Data sources and terms, baselines, experiments, calibration |
| [Production readiness report](docs/report/SaaS_Production_Readiness_Report.md) | Audit findings, fixes, test results, benchmarks, scorecard |
| [Contributing](CONTRIBUTING.md) | Setup, tests, the training pipeline, code standards |

## Limitations

- Only scanned signatures have been evaluated. A field evaluation on phone photos is the most
  important missing measurement.
- Error rates are per attempt; someone who keeps retrying multiplies their chance of acceptance.
- Genuine signers often get Not sure (42.6% of genuine test queries) and have to sign again.
- Scripts covered: Latin, Bengali, Devanagari, Persian, Assamese. No public Arabic collection with
  skilled forgeries was available.
- Strokeprint gives a second opinion. It is not proof of authorship and not for legal or
  financial decisions on its own.

## Licence and attribution

The source code is released under the [MIT licence](LICENSE).

The model was trained on CEDAR (Center of Excellence for Document Analysis and Recognition,
University at Buffalo), BHSig260 (Pal et al., 2016), UTSig (Soleimani et al., 2016), the
SigComp2011 Dutch offline set (Liwicki et al., 2011) and SOHI (CC BY 4.0, used for evaluation
only). These collections are licensed for research and non-commercial use, are not included in
this repository, and keep their own terms ([sources and terms](docs/experiments.md#data)). The
trained weights derive from them and are not distributed. A commercial deployment requires a
model retrained on data licensed for commercial use; the code, evaluation and calibration
pipeline apply unchanged.

Strokeprint gives a second opinion, not a guarantee: the software is provided as is, without
warranty, as stated in the licence.
