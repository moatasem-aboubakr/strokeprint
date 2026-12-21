# Model card

## Intended use

Strokeprint compares a handwritten signature with three reference signatures of the same person
and answers Same, Different or Not sure. It is decision support for a person who already has
the references in hand: a second opinion on whether a signature on paper was written by the same
hand. It is not an identity check, not proof of authorship, and not for legal or financial
decisions on its own.

The model is writer-independent: it was never trained on the people it checks, and it needs no
training per person. Three references are taken at the time of use and discarded afterwards.

## What a query can be

| Query | Description | How hard |
|---|---|---|
| Genuine | The same person signing again. No two signings are identical. | The model must tolerate natural variation. |
| Random forgery | Someone else's own signature. | Easy; the error should be close to zero. |
| Skilled forgery | Written by someone who has seen the signature and practised copying it. | The hard case, and the one published error rates are about. |

Accepting a forgery is the worse error. The thresholds are set for it, and the price is a third
answer, Not sure, which asks for a new signing.

## Data

Six public collections of flatbed scans (sources and terms in `docs/experiments.md`, Data):

| Collection | Script | Writers | Use |
|---|---|---|---|
| CEDAR | Latin | 55 | train, validation, test |
| BHSig260 | Bengali, Hindi | 100 + 160 | train, validation, test |
| UTSig | Persian | 115 | train, validation, test |
| SigComp2011, Dutch offline test set | Latin | 54 | train, validation, test |
| SOHI | Assamese | 123 | held out entirely |

Byte-identical files and re-saved copies of one scan within a writer are removed before
splitting; an image with conflicting labels is dropped (`results/audit/manifest_summary.json`,
`results/audit/within_writer_copies.json`). Every collection except SOHI is split 60/20/20 by writer
with a fixed seed, so no writer appears in more than one split; writers that share a
near-identical image are kept together (`results/audit/audit.json`, `near_duplicate_pairs_across_writers`;
split counts in `results/audit/splits_summary.json`). SOHI, chosen before any
model was trained, is never used for training or tuning.

The training data has known acquisition shortcuts. In CEDAR the paper of genuine and forged
scans differs; in several collections the ink's grey level separates genuine from forged by pen
and scanner. The model's input is therefore a binary ink mask on an exactly zero background
(`results/audit/audit.json` lists the features that still separate the classes after this change).

## Method

| Stage | What is done |
|---|---|
| Input | `preprocess`: EXIF rotation, per-channel lighting correction, darkest channel, ink separated relative to the image's own noise, specks and stray marks dropped relative to its stroke width, crop to the ink, fit into 224 x 448. |
| Network | ImageNet ResNet-34, global pooling, linear layer to 256 dimensions, unit length. |
| Training | Triplet loss on cosine distance, margin 0.2. Batches of 8 writers with 3 genuine signatures and 3 skilled forgeries each. Forgeries are only negatives; forgeries by forgers who also forged evaluation writers are excluded. Backbone frozen for 150 steps, then fine-tuned at a tenth of the head's learning rate; AdamW with a one-cycle schedule; 6 epochs of 250 steps. Augmentation imitates the camera and the paper, never the hand. |
| Score | Mean cosine similarity of the query to the three references, minus half the references' mean similarity to each other. |
| Decision | Same at or above `t_accept`, Different below `t_reject`, Not sure between. |
| Reference checks | Photo limits (cut off, paper edge, too small, blurry, faint), a minimum similarity between every pair of references, and a maximum: two references more alike than any two different signings of one validation writer are refused as a likely repeat of one signing (not measured on repeat photos). |

All thresholds are written by `calibrate.py` from validation writers into `thresholds.json`,
which also records the hashes of the weights and of `preprocess.py` and the device; the app
refuses a bundle whose hashes or device do not match.

## Evaluation protocol

- For each evaluation writer, ten times: draw three genuine signatures as references, then score
  that writer's other genuine signatures, their skilled forgeries, and as many genuine signatures
  of other writers of the same collection (random forgeries). The draws are fixed and saved.
- Skilled and random forgeries are reported separately, never averaged.
- Metrics: equal error rate; genuine acceptance at fixed skilled-forgery acceptance; at the
  frozen thresholds, the share of each query type answered Same, Not sure and Different.
- 95% intervals come from resampling writers, the independent unit, not pairs.
- Collections are weighted equally when pooled; BHSig-Bengali and BHSig-Hindi count as one.
- Models are compared on genuine acceptance at a shared 1% skilled-forgery acceptance on
  validation writers, with a paired writer bootstrap of the difference.
- Validation writers are used freely. Test writers and the held-out collection were scored once,
  after the model, the score rule and every threshold were frozen; the evaluation tool refuses a
  second scoring.

## Results

On test writers and the held-out collection (`results/evaluation/eval_final_test.json`,
`results/evaluation/eval_final_heldout.json`):

| Collection | Writers | Skilled EER, 3 references | Random EER | Skilled EER, 1 reference |
|---|---|---|---|---|
| BHSig-Bengali | 20 | 0.058 [0.028, 0.092] | 0.038 | 0.095 |
| BHSig-Hindi | 32 | 0.076 [0.041, 0.109] | 0.040 | 0.120 |
| CEDAR | 11 | 0.116 [0.063, 0.164] | 0.026 | 0.196 |
| SigComp2011 Dutch | 10 | 0.159 [0.108, 0.209] | 0.012 | 0.224 |
| UTSig | 23 | 0.199 [0.159, 0.228] | 0.027 | 0.263 |
| SOHI (held out) | 123 | 0.177 [0.159, 0.196] | 0.035 | 0.240 |

At the operating point the app uses, on test writers, over the reference triples that pass the
agreement check (95.7% of draws; `passing_triples` in the same file), pooled:

| Query | Same | Not sure | Different |
|---|---|---|---|
| Genuine | 0.547 | 0.426 | 0.027 |
| Skilled forgery | 0.022 | 0.394 | 0.585 |
| Random forgery | 0.0003 | 0.028 | 0.972 |

114 of 2,765 distinct skilled-forgery images were accepted in at least one of ten reference
draws (95% upper bound on that rate: 0.048). On SOHI the same thresholds accept 3.9% of
skilled-forgery trials, above the 2% target set on validation writers.

Published results for comparison, all writer-independent and on scans: SigNet (Dey et al.,
2017) reports accuracy 100% on CEDAR, 86.1% on BHSig-Bengali and 84.6% on BHSig-Hindi, comparing
single pairs with a threshold swept on the test pairs; MS-SigNet (Huang and Lu) reports EER 3.5%
on CEDAR, 6.1% and 6.7% on BHSig with one reference and a threshold chosen on the test pairs;
de Moura, Sabourin and Cruz (2026) report 14.4-16.1% on CEDAR with three references and one
global threshold. Strokeprint's one-reference figures are worse than MS-SigNet's. Its
three-reference CEDAR figure is below de Moura et al.'s range, but its interval contains that
range, and two effects that cannot be separated here push it down: it trains with skilled
forgeries of other CEDAR writers, and CEDAR's forgers are not identified, so one forger may
appear among both training and test writers.

## Operating point

Calibration froze thresholds for skilled-forgery acceptance targets of 0.1%, 0.5%, 1% and 2% on
validation writers before test writers were scored. The app uses the target with the most
correct minus wrong answers on validation writers, genuine and skilled-forgery queries weighted
equally and Not sure counted as neither: 0.856 at 0.5%, 0.924 at 1% and 1.015 at 2%
(`results/calibration/calibration.json`), so 2%. This choice was made after test writers had been scored;
the rule uses validation writers only. The other points and their test figures are in the same
files.

## Limitations

- **No phone photos were evaluated.** Every figure above is on flatbed scans. The photo limits
  come from scans degraded on purpose; a field evaluation on phone photos is the most important
  missing measurement.
- **Rates are per attempt.** Someone who keeps retrying multiplies their chance of acceptance,
  and Not sure invites another attempt.
- **Genuine signers often get Not sure** (0.426 of genuine test queries) and have to sign again.
- **Scripts.** Latin, Bengali, Devanagari, Persian and Assamese only; no public Arabic collection
  with skilled forgeries was found, so Persian is the nearest training script.
- **Held-out drift.** On SOHI, a collection never seen in development, skilled-forgery acceptance
  was 3.9% against a 2% target: new populations can behave worse than validation suggests.
- **Residual shortcuts.** BHSig-Hindi, UTSig and SigComp keep weak acquisition cues in the ink
  mask (stroke width, sharpness), which the network could use.

## Licensing

The training collections are licensed for research and non-commercial use (CEDAR and BHSig260
state no terms; UTSig allows non-commercial academic use; SigComp2011 allows research use and
forbids showing its images in publications; SOHI is CC BY 4.0). The trained weights derive from
them and are not distributed. A commercial service needs a model retrained on data licensed for
commercial use; the code, the evaluation protocol and the calibration carry over unchanged.
