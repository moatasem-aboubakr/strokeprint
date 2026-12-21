# Engineering record

How the model, its thresholds and the service were built and checked: each decision with its
reason, each experiment with its configuration, result file and conclusion. A number appears
here only if a script in this repository wrote it to a file under `results/`, and the text names
that file. Experiments that did not help are recorded with the ones that did.

## Environment

MacBook Pro, Apple M5 (10 cores), 16 GB, macOS 26.7; Python 3.12 with torch 2.15, torchvision
0.29, numpy 2.5, opencv-python-headless 5.1, Pillow 13, FastAPI 0.165; training on the Apple GPU
(`mps`). Throughput of one training step at batch 32 (`results/benchmarks/timing.json`): ResNet-34 at
224 x 448, 53.8 images per second; ResNet-18 at the same canvas, 89.9. Compute was budgeted at
about four full training runs, which set the scope of the experiments below.

## Data

### Sources and terms (pages opened when the data was obtained)

| Collection | Source | Terms | Used |
|---|---|---|---|
| CEDAR | cedar.buffalo.edu (link in the SigNet paper) | none stated | yes |
| BHSig260 | the SigNet paper's link to a Google Drive archive | none stated | yes |
| UTSig | official page unreachable; Kaggle copy `sinjinir1999/utsignature-verification`, 8,280 files matching the paper's count | paper: participants consented to any non-commercial academic purpose | yes |
| SigComp2011 | IAPR TC11, archives opened with the disclaimer password | research use, cite Liwicki et al. 2011, no images in publications | Dutch offline test set only |
| SOHI | Mendeley Data | CC BY 4.0 | held out |
| IndoSign | Mendeley Data | CC BY-NC-ND 4.0 plus a signed data use agreement | not used: the agreement could not be completed in time |
| MCYT-75, GPDS Synthetic | BiDA Lab, GPDS | licences signed by faculty or research staff, non-commercial | not requested |
| ASVAR (Arabic) | Kaggle | licence unknown, images reportedly scraped | not used |

No established public Arabic offline signature collection with skilled forgeries was found.
Signature-trained weights checked: `luizgh/sigver` and `tallesbrito/contrastive_sigver` (code
BSD-3; weights trained on GPDS, non-commercial). SigComp2011 uses only the 54 writers of the
Dutch offline test set, because the source does not say whether its training and test writer
numbers denote the same people.

### Manifest, copies and audit

`python -m strokeprint.data manifest`: 30,829 files, 29,764 distinct images in 997 groups of
byte-identical copies; each image is kept once, because a copy of a reference scored as a query
has similarity 1. One image carried two labels and is dropped, leaving 29,763 images from 607
writers (`results/audit/manifest_summary.json`). Re-saved copies of one scan within a writer (different
bytes, near-identical ink) are found by ink-mask overlap above 0.8 and dropped before the splits:
211 copies in 210 groups (`results/audit/within_writer_copies.json`). Near-duplicates across writers
are found with a 128-bit difference hash at a 1-bit cut-off; looser cut-offs paired visibly
different signatures. One true cross-writer duplicate remains in UTSig, so writers 86 and 87 are
kept in one split. Counts, sizes and edge contact per collection: `results/audit/audit.json`.

### The ink mask and the shortcut probe

A first audit with grey-level ink showed mean ink intensity separating genuine from forged in
SigComp2011, CEDAR and UTSig far more than elsewhere: the classes were told apart by pen and
scanner. That audit output was overwritten by the rerun, so its values are not reported. The
canonical image became the binary ink mask (area-resampled, so edges stay smooth). In the rerun
(`results/audit/audit.json`, `shortcut_probe_auc`), features carrying no handwriting shape that still
separate the classes by 0.1 or more of AUC include raw image size in BHSig-Bengali, stroke width
and ink fraction in BHSig-Hindi and UTSig (UTSig's genuine signatures were written in boxes of
six sizes), and sharpness in SigComp2011. Raw size is invisible after the fit into the canvas;
stroke width, ink fraction and sharpness are not, so a weak acquisition cue remains there.

Ink thresholds are relative to the image's own paper noise (median and MAD of darkness; strong
at 8 and weak at 5 noise standard deviations), after a test showed a page of pure sensor noise
coming out as ink with fixed thresholds.

### Splits, trials and cache

Splits by writer, seed 0, 60/20/20 within each collection, SOHI held out
(`results/audit/splits_summary.json`; train/validation/test writers: CEDAR 33/11/11, BHSig-Bengali
60/20/20, BHSig-Hindi 96/32/32, UTSig 69/23/23, SigComp2011 33/11/10). `check_splits` asserts
every writer in one split, linked writers together, no identical image in two splits, SOHI only
held out. Fixed trials: ten reference triples per evaluation writer, their genuine queries,
their skilled forgeries (UTSig opposite-hand images excluded) and as many random forgeries.
Canonical images are cached per canvas with the hash of `preprocess.py`; every reader refuses a
stale cache.

## Evaluation harness

`strokeprint/evaluate.py` implements the protocol of `docs/model.md`; the metrics are tested on
synthetic scores with known answers (`tests/test_metrics.py`). Sanity checks on validation
writers (`results/evaluation/eval_baselineA_imagenet_resnet34_val.json`): random scores give skilled EER
0.502; an image embedded twice has cosine 0.99999988; shuffling scores across queries gives EER
0.498 against 0.251 unshuffled.

Two independent reviews, one of leakage between splits and one of the metrics, each finding
checked by a separate reviewer trying to refute it, led to these fixes:

1. Re-saved copies of one scan within a writer were scored against themselves; they are now
   removed before the splits (above).
2. Forgers crossed splits (UTSig's single skilled forger forged every writer; most SigComp2011
   forgers forged writers in several splits). Training now leaves out forgeries by any forger
   who also forged an evaluation writer: 33 forgers, 701 forgeries; 10 training writers left
   without forgeries are not sampled (`results/training/train_resnet34_triplet_s0.json`, `training_data`).
   CEDAR's forgers are not identified, so this cannot be enforced there. A run started before
   this fix was stopped and is not reported.
3. Test and held-out reports use the thresholds frozen by calibration instead of fitting them on
   the scored split; the one-reference score uses a random reference of each triple; outcome
   shares weight collections equally; `upper_bound(n, n)` returns 1.

## Baselines

| Baseline | Result file | Skilled EER on validation writers (BHSig-B, BHSig-H, CEDAR, SigComp, UTSig) | Genuine acceptance at 1% |
|---|---|---|---|
| A: frozen ImageNet ResNet-34, cosine | `results/evaluation/eval_baselineA_imagenet_resnet34_val.json` | 0.170, 0.191, 0.217, 0.271, 0.286 | 0.173 |
| Frozen SigNet-S (signature-trained), cosine | `results/evaluation/eval_frozen_signet_s_val.json` | 0.152, 0.218, 0.223, 0.285, 0.257 | 0.174 |
| B: SigNet (Dey et al.) trained on pairs | `results/evaluation/eval_baselineB_signet_contrastive_val.json` | 0.221, 0.304, 0.286, 0.357, 0.346 | |

Baseline A sits where MS-SigNet's frozen ImageNet baseline does (17.0-23.1% EER on BHSig and
CEDAR). Baseline B is far from SigNet's published BHSig figures: at 13-19 images per second only
2 of the paper's 20 epochs fit, and validation EER was still falling between them (0.385 to
0.355), so it is under-trained, not evidence about the architecture.

## Model development

Every run: 6 epochs of 250 steps, triplet loss with margin 0.2, 8 writers x (3 genuine + 3
skilled) per batch, AdamW, one-cycle schedule, 150 frozen-backbone steps, checkpoint chosen by
genuine acceptance at a shared 1% skilled-forgery acceptance on validation writers.

| Run | Change | Result file | Conclusion |
|---|---|---|---|
| `signet_s_triplet_s0` | SigNet-S initialisation, 150 x 220 | `results/training/train_signet_s_triplet_s0.json`, `results/evaluation/eval_signet_s_triplet_s0_val.json` | Selection metric 0.202, modestly above Baseline A. |
| `resnet34_triplet_s0` | ImageNet ResNet-34, 224 x 448 | `results/training/train_resnet34_triplet_s0.json`, `results/evaluation/eval_resnet34_triplet_s0_best_val.json` | Beats SigNet-S beyond noise: +0.120 [0.047, 0.228] at 1% (`results/comparisons/compare_resnet34_vs_signet_s.json`). Becomes the base. |
| `resnet34_cotuplet_s0` | Co-tuplet loss (MS-SigNet) | `results/evaluation/eval_resnet34_cotuplet_s0_val.json` | Within noise on the selection metric (`results/comparisons/compare_cotuplet_vs_triplet.json`); the simpler triplet loss stays. |
| `resnet34_triplet_s1`, `_s2` | Seeds 1 and 2 | `results/evaluation/eval_resnet34_triplet_s1_val.json`, `results/evaluation/eval_resnet34_triplet_s2_val.json` | Seed spread 0.03 at 1% (0.322, 0.336, 0.308), far below the writer-bootstrap interval of one run (about +/-0.1). |
| `resnet34_triplet_long_s0` | 10 epochs | `results/training/train_resnet34_triplet_long_s0.json` | No gain beyond noise (`results/comparisons/compare_long_vs_seed1.json`). |

The selection metric preferred epoch 2 of the first ResNet-34 run while epoch 5 had a lower EER;
the paired comparison did not separate them (`results/comparisons/compare_resnet34_triplet_s0_final_vs_best.json`),
so the agreed checkpoint rule stood.

Score rule (no retraining; `results/evaluation/eval_signet_s_triplet_s0_val.json`, `rules`): the mean
similarity minus half the references' agreement beat the plain mean, the maximum, the minimum
and the prototype; subtracting all of the agreement collapsed the shared threshold because the
score scale then differs by collection. On the final model calibration confirms the choice:
+0.120 [0.046, 0.173] at 1% over the plain mean (`results/calibration/calibration.json`).

Two experiments in a row failing to beat the best ended the search within the compute budget.
Not run: a SigNet-style network with the same head, camera simulation (it needs phone photos),
grey against binary ink in training (decided by the shortcut probe instead), canvas size, a
learned comparison on |f(a) - f(b)|, test-time augmentation.

Final model: seed 1 of the starting configuration (`runs/resnet34_triplet_s1/best.pth`, epoch
5), the highest selection metric among the candidates (0.336).

## Calibration

`python -m strokeprint.calibrate --weights runs/resnet34_triplet_s1/best.pth` writes
`weights/thresholds.json` and `results/calibration/calibration.json`:

- Agreement limit 0.405: 96.2% of genuine validation triples pass (95.0% with collections
  weighted equally).
- At the 2% operating point on validation writers' passing triples: genuine Same 0.506, Not
  sure 0.474, Different 0.020; skilled Same 0.014.
- Photo limits from degradation sweeps of 30 validation writers: sharpness 1.35 and ink box 265
  px where genuine acceptance first left the clean interval (blur 3.0, shrink 0.4); contrast to
  noise 7.4, the 5th percentile at the darkest level that still found ink, which had not yet
  worsened verification.
- Operating point by net correct answers (`docs/model.md`): 2%.

Validation under the installed rule and thresholds (`results/evaluation/eval_final_val.json`,
`calibrated_rule`): skilled EER BHSig-Bengali 0.141, BHSig-Hindi 0.064, CEDAR 0.120, SigComp
0.177, UTSig 0.210. Test and held-out results are in `docs/model.md`; validation and test agree
within their intervals on four of five collections, BHSig-Bengali (0.141 against 0.058, 20
writers each) being the widest gap.

The 2% thresholds were frozen with the others before test writers were scored; the choice of
2% among them was made afterwards, by the validation rule above, without the test figures.

## Field evaluation

Not performed. No phone photos have been collected, so nothing is measured on photos; the photo
limits come from degraded scans. The capture flow (camera opening from the page in Safari on an
iPhone, uploads, upright crops) was checked by hand without recorded measurements.

## Release hardening, 2026-12-07

See `docs/report/SaaS_Production_Readiness_Report.md` for the audit, every finding and its
evidence. Changes that touch the model's input or its thresholds:

- `preprocess.py` changed only for inputs outside the training data: no zero-width resize for
  images thousands of times wider than tall; the stray-mark search capped at 22 px stroke width
  (the widest strokes in the collections are 21.32 px, in UTSig: `results/audit/audit.json`,
  `stroke_width_px`), after an upload of thick bars made it run for over a minute; transparent
  images put on white (145 dataset images carry an alpha channel and none is see-through anywhere:
  `results/audit/audit.json`, `transparency`). The app's 224 x 448 cache was rebuilt and all 29,552
  canonical images compared byte for byte with the previous cache: none changed
  (`results/audit/cache_identity.json`). The 150 x 220 and 155 x 220 caches, used only by the SigNet
  baselines, were not rebuilt; they are stale, and every reader refuses them until
  `python -m strokeprint.data cache --canvas ...` rebuilds them. The audit was rerun on the current
  manifest (after the within-writer copies were dropped), so its counts describe the data the
  splits use; its near-duplicate pairs, which link writers in the splits, are unchanged.
- Calibration added two limits from validation writers without moving the others: the largest
  outline of any validation image (a sheet photographed on a desk turns into its own outline),
  and the highest similarity between two different genuine signings of one writer (one signing
  photographed twice).
- A CPU bundle for the container is calibrated on CPU from the same validation writers.
