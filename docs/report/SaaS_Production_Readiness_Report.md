# Strokeprint: Production Readiness Report

<div class="cover">
<p class="meta">Signature verification service &middot; version 0.2.0 &middot; audit and hardening of 7 December 2026<br>
Scope: the web service, its page, the model pipeline it depends on, the container and CI.</p>
<div class="verdict"><strong>Recommendation: CONDITIONAL GO</strong> for a non-commercial, self-hosted deployment behind a TLS proxy, as decision support. <strong>NO-GO</strong> for a paid service with the current model: its training data is licensed for research and non-commercial use only. Details in section 21.</div>
</div>

## 1. Executive summary

Strokeprint, a signature verification service, was audited and hardened for deployment.
Six independent auditors and a second review of the changes confirmed 41 issues: 1 critical,
3 high, 19 medium and 18 low. 36 are fixed and verified by a regression test or a measurement,
2 are partially resolved, 2 are documented defects that need retraining, and 1 is an accepted
risk (plain HTTP in local mode).

- **Critical, fixed.** A phone photo of a sheet lying on a desk was read as the sheet's outline;
  the signature was deleted and a blank sheet could be accepted. A calibrated check now refuses
  such photos with an instruction.
- **High, fixed.** Any device on the network could read or replace a person's reference
  signatures, and any web page they visited could too (CSRF). Every page now has its own session
  token; foreign requests get no data. The core flow was not usable by keyboard (WCAG 2.1.1);
  it now is, and axe-core finds 0 WCAG A/AA violations.
- **Model integrity preserved.** The preprocessing changes were made only for inputs outside the
  training data. All 29,552 canonical images are byte-identical and recalibration reproduced every
  frozen threshold, so the published accuracy describes the deployed service exactly.
- **Measured.** 109 tests pass (54 before), including end-to-end tests in Chrome and a test that
  the app's answers reproduce the calibration report. A 12 MP photo is answered in about 0.2 s on
  the development Mac and 0.4 s in the CPU container; the page stays responsive during
  processing (0.001 s against 0.09 to 0.15 s).
- **Productized.** Renamed Strokeprint, academic material removed, documentation rewritten,
  interface redesigned, CPU container, Compose hardening, CI.

Readiness score 76 of 100 (section 16). Recommendation: **CONDITIONAL GO** for a non-commercial,
self-hosted deployment behind a TLS proxy, as decision support; **NO-GO** for a paid service until
the model is retrained on commercially licensed data and evaluated on phone photos.

## 2. Scope, method and what was not built

The engagement had three successive requests: harden the existing application to production
standard; then make it a deployable, organized product published on GitHub with a refined
interface; then present it as a commercial product rather than an academic one.

Method. A baseline was measured first: tests, lint, a dependency audit, black-box probes of the
running server, and a browser audit at phone size (`evidence/before/`). Six independent auditors
then examined a frozen copy of the original code, one area each (web security, input
robustness, page and accessibility, model and evaluation correctness, tests and documentation,
operations), and every finding was re-checked by a separate verifier instructed to refute it.
Fixes were made, regression tests added, and a second independent review examined the changes.
Every number below names the file it comes from.

Not built, and why:

| Requested capability | Decision | Reason |
|---|---|---|
| User accounts, organizations, multi-tenancy | Not built | The service needs no stored identity: each visitor's references live in a short session in memory. Accounts would add a database of personal data without serving the product's function. |
| Subscriptions, billing, payments | Not built | The model is trained on data licensed for research and non-commercial use (section 12); charging for it is not permitted. A commercial launch needs a retrained model first. |
| Persistent storage of signatures | Not built | Stored signature templates would make the service a processor of biometric-adjacent personal data with retention, export and deletion duties, for no product benefit. |
| Database, migrations, backups of user data | Not applicable | There is no user data at rest. The only state is the model bundle. |
| Email verification, password recovery, MFA, RBAC, admin dashboard | Not applicable | No accounts. |

These are product decisions recorded in `docs/model.md` and `CHANGELOG.md`; they can be revisited
when a commercially licensed model exists.

## 3. The product

Strokeprint compares a handwritten signature with three reference signatures of the same person,
photographed with a phone, and answers Same, Different or Not sure. It checks every photo first
(cut off, sheet edge visible, too small, blurry, faint) and checks that the three references
agree and are three different signings. It is writer-independent: no enrolment, no training per
person, nothing stored. It runs on a Mac's GPU for phones on the local network, or on CPU in a
container behind a TLS proxy.

Differentiators that the evidence supports: a calibrated abstention band instead of a forced
binary answer; thresholds and photo limits derived from data and locked to the exact model and
preprocessing by hashes; an evaluation protocol that mirrors use (three references, writer-
disjoint splits, a held-out collection, writer-bootstrap intervals, test data scored once).

## 4. Architecture

One Python package, `strokeprint/`, used two ways: an offline pipeline that builds the model and
its thresholds from public signature collections, and a FastAPI service that uses them. One
function, `preprocess`, turns every image into the model's input in both
(`docs/architecture.md`).

| Layer | Technology | Why this choice |
|---|---|---|
| Model | PyTorch, ResNet-34 embedding, triplet loss | Measured best of the candidates within the compute budget (`docs/experiments.md`). |
| Image processing | OpenCV, Pillow, pillow-heif | Phone photos arrive as JPEG or HEIC with EXIF rotation. |
| Service | FastAPI on uvicorn, one process | One model and one photo at a time: a queue, a second service or a database would add failure modes without adding capacity on one machine. |
| Sessions | In-memory, token per page, LRU and idle expiry | Nothing about a person needs to persist. |
| Page | One static HTML file, no framework or build step | Small attack surface; the strict CSP hashes its only script and style. |
| Packaging | uv lockfile; Docker image with CPU-only torch | Reproducible installs; the image carries no data and no weights. |
| CI | GitHub Actions: lint, tests, dependency audit, image build | Every push is checked; actions pinned by commit. |

Concurrency: endpoints are asynchronous on one event loop; photo decoding, preprocessing and
inference run in a worker thread under one lock, so the server keeps answering health checks,
page loads and Start over while a photo is processed. The session is looked up again after each
await, with no await between that lookup and the change to the references.

## 5. Machine learning methodology and data

Summarized from the model card (`docs/model.md`) and the engineering record
(`docs/experiments.md`); every number there names its results file.

- Data: CEDAR, BHSig260 (Bengali, Hindi), UTSig, SigComp2011 Dutch for development; SOHI held
  out entirely. 29,763 distinct images from 607 writers after removing byte-identical and
  re-saved copies (`results/audit/manifest_summary.json`, `results/audit/within_writer_copies.json`).
- Splits by writer, 60/20/20 within each collection, writers sharing a near-identical image kept
  together; forgeries by forgers who also forged evaluation writers excluded from training.
- Input: a binary ink mask, because paper and ink grey level separated genuine from forged by
  acquisition in the training data (`results/audit/audit.json`).
- Baselines: frozen ImageNet ResNet-34 (genuine acceptance 0.173 at 1% skilled-forgery
  acceptance), frozen SigNet-S (0.174), SigNet trained on pairs (under-trained within budget).
- Final model: ResNet-34 with triplet loss, 0.336 on the same metric; three seeds spread 0.03,
  far below the writer-bootstrap interval of one run.
- Ablations: co-tuplet loss and a longer schedule did not beat the base beyond noise; the score
  rule with reference-agreement normalization beat the plain mean by 0.120 [0.046, 0.173]
  (`results/calibration/calibration.json`).
- Results on test writers and the held-out collection, scored once: skilled-forgery EER 0.058 to
  0.199 by collection, 0.177 on the held-out one; at the operating point 2.2% of skilled forgeries
  answered Same, 3.9% on the held-out collection (`results/evaluation/eval_final_test.json`,
  `results/evaluation/eval_final_heldout.json`).
- Limitation that matters most: nothing has been measured on phone photos.

## 6. Testing methodology and scope

| Layer | What was tested | How |
|---|---|---|
| Static | Formatting and lint on the package, tests and report scripts | `ruff format --check`, `ruff check` |
| Unit | Preprocessing invariances, splits, metrics with known answers, thresholds, photo and agreement checks, the verdict rule | `pytest` |
| Integration | The API on validation writers through the real model, including that the app's answers reproduce the calibration report | `tests/test_api.py` |
| HTTP and security | Sessions, cross-site requests, races with Start over, upload and pixel limits, refused formats, the scan limit, errors, headers, the busy queue, eviction | `tests/test_server.py` |
| End to end | The page in Google Chrome at phone size: keyboard-only use, error messages, independent tabs, CSP enforced | `tests/test_page.py` (Playwright) |
| Black-box | Probes of the running server before and after, crafted inputs from the audit | `tools/probe.py`, `evidence/*/probe.json` |
| Accessibility | axe-core WCAG 2.0 to 2.2 A and AA rules, keyboard order, accessibility tree | `tools/ui_audit.py`, `evidence/*/ui_audit.json` |
| Performance | Latency per photo type, first photo, 1 to 8 pages at once, memory over 150 photos, responsiveness | `python -m strokeprint.bench`, `results/benchmarks/bench_*.json` |
| Supply chain | Known vulnerabilities in the 57+ locked packages | `uv audit` |
| Reproducibility | Canonical images of all 29,763 dataset images and every threshold after the preprocessing change | `tools/cache_identity.py`, recalibration |

Environment: MacBook Pro, Apple M5, 16 GB, macOS 26.7; Python 3.12; Chrome 158; Docker 29 in a
4-CPU, 4 GB Linux VM (colima) for the container. The machine was shared with other workloads
during parts of the audit; benchmarks were run back to back on both versions and the load
average is recorded with them.

## 7. Findings: severity overview

41 issues were confirmed: by the baseline probes, by the six-area audit (each finding
re-checked by a verifier trying to refute it), and by the review of the changes (25 confirmed,
3 rejected). Two medium issues (SEC-08, SEC-09) were introduced by the first round of fixes and
caught by that review.

| Severity | Issues |
|---|---|
| Critical | 1 |
| High | 3 |
| Medium | 19 |
| Low | 18 |
| Informational | 0 |

| Status | Issues |
|---|---|
| Fixed | 36 |
| Partially resolved | 2 |
| Open | 2 |
| Accepted risk | 1 |

Severity reflects a deployment that other people can reach: a hostile client on the network or
the internet, and visitors who must not see each other's data.

## 8. Issue register

| ID | Title | Severity | Component | Status |
|---|---|---|---|---|
| BUG-01 | A sheet photographed on a desk is read as its own outline; the signature is deleted and a blank sheet can pass | Critical | Preprocessing / photo checks | Fixed, verified |
| SEC-01 | Any device on the network could read the enrolled person's reference crops | High | Server | Fixed, verified |
| SEC-02 | Cross-site requests could replace references or reset the session (CSRF) | High | Server | Fixed, verified |
| A11Y-01 | Reference slots and the check button could not be reached by keyboard or screen reader (WCAG 2.1.1, Level A) | High | Page | Fixed, verified |
| SEC-03 | Request body read into memory with no size limit | Medium | Server | Fixed, verified |
| SEC-04 | A small progressive JPEG with thousands of scans kept the decoder busy | Medium | Server / decoding | Fixed, verified |
| SEC-05 | An image of thick bars made stray-mark removal run for over a minute | Medium | Preprocessing | Fixed, verified |
| SEC-06 | All image work ran on the event loop, stalling every request | Medium | Server | Fixed, verified |
| SEC-07 | EPS uploads would be written to a temporary file and run through Ghostscript | Medium | Server / decoding | Fixed, verified |
| SEC-08 | Stalled uploads could hold every processing slot (introduced by the first fix, found in review) | Medium | Server | Fixed, verified |
| SEC-09 | Any client could end every live session with 100 resets (introduced by the first fix, found in review) | Medium | Server | Fixed, verified |
| SEC-10 | Slow or idle connections could exhaust the 256 file descriptors macOS allows | Medium | Server / operations | Partially resolved |
| SEC-11 | DNS rebinding gave a visited web page same-origin access | Medium | Server | Partially resolved (residual: it can open sessions) |
| BUG-02 | The result showed the page's cached references, not the ones the verdict used | Medium | Page / server | Fixed, verified |
| BUG-03 | Start over during an upload: the old photo landed in the new session; a check could crash with 500 | Medium | Server | Fixed, verified |
| BUG-04 | The same photo used as all three references was accepted | Medium | Reference checks | Fixed, verified |
| BUG-05 | Images thousands of times wider than tall crashed preprocessing (500) | Medium | Preprocessing | Fixed, verified |
| BUG-06 | Server errors were reported to the person as a network failure | Medium | Page / server | Fixed, verified |
| BUG-07 | The server could not start without a network | Medium | Server | Fixed, verified |
| BUG-08 | A failed check left the previous verdict on screen (found in review) | Medium | Page | Fixed |
| SEC-14 | Plain HTTP in local mode | Medium | Deployment | Accepted risk |
| QA-01 | Tests never checked the app's verdicts against calibration | Medium | Tests | Fixed, verified |
| QA-02 | Start over, refused retakes and the reference checks were untested | Medium | Tests | Fixed, verified |
| BUG-09 | Transparent images were refused as 'no signature' | Low | Preprocessing | Fixed, verified |
| BUG-10 | Malformed EXIF or PNG chunks caused 500s | Low | Server / decoding | Fixed, verified |
| BUG-11 | Pages and server could disagree after a restart, a timeout or overlapping requests | Low | Page | Fixed, verified |
| BUG-12 | Phone dropping an upload printed a traceback; Ctrl+C hung during a stalled upload | Low | Server / operations | Fixed |
| BUG-13 | Mac idle-sleeps during a session | Low | Operations | Fixed (documented) |
| A11Y-02 | Status messages and verdicts were not announced (WCAG 4.1.3, AA) | Low | Page | Fixed, verified |
| A11Y-03 | Slot borders had 1.6:1 contrast (WCAG 1.4.11) | Low | Page | Fixed |
| A11Y-04 | No main landmark; small Start over target (WCAG 2.5.8) | Low | Page | Fixed, verified |
| SEC-12 | No security headers; API documentation endpoints exposed | Low | Server | Fixed, verified |
| SEC-13 | Images up to 179 megapixels were decoded (about 2 GB of memory) | Low | Server | Fixed, verified |
| QA-03 | Calibration helpers untested; tests skipped silently outside the repository root; deprecated test client | Low | Tests | Fixed, verified |
| QA-04 | Test and held-out writers could be scored again silently | Low | Evaluation | Fixed, verified |
| DOC-01 | Documentation claims not supported by their cited files (grey-level shortcut, weighting, operating-point timing, copy check, outcome table) | Low | Documentation | Fixed |
| ML-01 | The paper estimate resamples bilinearly where area averaging was intended | Low | Preprocessing | Open (documented) |
| ML-02 | A dark object on the sheet inflates the stroke width and can drop small dots | Low | Preprocessing | Open (documented) |
| REV-01 | Review fixes to the page: drops during Start over, proxy errors, expired sessions, concurrent uploads, copy label | Low | Page | Fixed |
| REV-02 | 500 replies bypassed security headers and logs; Docker startup message pointed at the container IP; non-numeric slots got 422 | Low | Server | Fixed, verified |
| REV-03 | Benchmark hung when its server failed; max_outline taken over images the app never checks | Low | Tooling / calibration | Fixed |

### BUG-01: A sheet photographed on a desk is read as its own outline; the signature is deleted and a blank sheet can pass

| Field | Detail |
|---|---|
| Severity | Critical |
| Component | Preprocessing / photo checks |
| Root cause | The paper estimate cannot follow the sharp step at the sheet's edge, so the edge becomes a thick band of 'ink'; that band sets the stroke-width scale, and the real signature is removed as a stray mark. No check caught it. |
| Impact | The most natural phone photo (a whole sheet on a table) gives a meaningless comparison; a blank sheet was answered Same in the audit. |
| Reproduction evidence | Audit reproduction; canonical image of a synthetic desk photo was a rectangle outline (outline score 0.924 against at most 0.218 for every dataset image). |
| Fix | New photo check `paper_edge`: the share of the ink box's sides lined with ink; the limit is the largest value of any validation image, written by calibration (0.218). |
| Files | quality.py, verify.py, calibrate.py |
| Validation | test_a_sheet_photographed_on_a_desk_is_refused, test_outline_tells_the_edge_of_a_sheet_from_a_signature |
| Status | Fixed, verified |

### SEC-01: Any device on the network could read the enrolled person's reference crops

| Field | Detail |
|---|---|
| Severity | High |
| Component | Server |
| Root cause | One global session with no authentication; every reference reply carried all three crops. |
| Impact | Signature images (personal data) disclosed to anyone on the same Wi-Fi. |
| Reproduction evidence | evidence/before/probe.json: cross_device_reference_read returned 2 victim crops. |
| Fix | Per-page session token (128-bit, header only, in memory); calls without a live token get 409 and no reference data. |
| Files | server.py, index.html |
| Validation | test_another_device_or_an_old_page_can_neither_read_nor_change_the_references |
| Status | Fixed, verified |

### SEC-02: Cross-site requests could replace references or reset the session (CSRF)

| Field | Detail |
|---|---|
| Severity | High |
| Component | Server |
| Root cause | State-changing POSTs accepted without any token; a no-cors request from any web site is sent without a preflight. |
| Impact | A web page the person visits could swap references so a forgery is answered Same, or wipe their work. |
| Reproduction evidence | evidence/before/probe.json: cross_site_reference_replace accepted. |
| Fix | Opening a session requires the custom X-Session header, which another origin cannot send without a CORS preflight the server never grants; photo calls require a live token. |
| Files | server.py, index.html |
| Validation | test_a_page_on_another_site_cannot_open_or_end_a_session |
| Status | Fixed, verified |

### A11Y-01: Reference slots and the check button could not be reached by keyboard or screen reader (WCAG 2.1.1, Level A)

| Field | Detail |
|---|---|
| Severity | High |
| Component | Page |
| Root cause | File inputs hidden with display:none inside labels; only Start over was focusable. |
| Impact | The core flow was unusable without a pointer. |
| Reproduction evidence | evidence/before/ui_audit.json: tab order reached only 'Start over'. |
| Fix | Inputs visually hidden but focusable, visible focus ring, verdict receives focus. |
| Files | index.html |
| Validation | test_the_whole_check_works_from_the_keyboard |
| Status | Fixed, verified |

### SEC-03: Request body read into memory with no size limit

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server |
| Root cause | await request.body() with no cap. |
| Impact | A single request could exhaust memory. |
| Reproduction evidence | evidence/before/probe.json: a 256 MB body was accepted. |
| Fix | Bodies over 32 MB refused before they are read. |
| Files | server.py |
| Validation | test_a_body_larger_than_any_phone_photo_is_refused |
| Status | Fixed, verified |

### SEC-04: A small progressive JPEG with thousands of scans kept the decoder busy

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server / decoding |
| Root cause | libjpeg decodes every scan; no scan limit, all formats accepted. |
| Impact | One 308 KB upload occupied the processor for many seconds (CPU exhaustion). |
| Reproduction evidence | Audit reproduction: 10,000 scans, 12.8 CPU seconds; evidence/*/probe.json crafted_inputs. |
| Fix | Formats allowlisted (JPEG, PNG, HEIC) from the header; JPEGs with more than 64 scans refused before decoding. |
| Files | server.py |
| Validation | test_a_jpeg_of_too_many_scans_is_refused_before_decoding, test_only_jpeg_png_and_heic_are_read |
| Status | Fixed, verified |

### SEC-05: An image of thick bars made stray-mark removal run for over a minute

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Preprocessing |
| Root cause | The dilation kernel grows with the measured stroke width, with no cap. |
| Impact | CPU exhaustion from a 15 KB file. |
| Reproduction evidence | Audit reproduction: 70 CPU seconds for a 909 px kernel; evidence/*/probe.json crafted_inputs. |
| Fix | Search radius capped at 22 px stroke width; no dataset image exceeds 21.32 px, and all 29,552 canonical images are byte-identical. |
| Files | preprocess.py |
| Validation | results/audit/cache_identity.json; crafted-input timing |
| Status | Fixed, verified |

### SEC-06: All image work ran on the event loop, stalling every request

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server |
| Root cause | Synchronous decoding and inference inside async handlers. |
| Impact | Page loads, Start over and health checks waited for any photo. |
| Reproduction evidence | evidence/before/probe.json: page load took 0.67 s during a 48 MP photo. |
| Fix | Worker thread under one model lock; the loop keeps answering. |
| Files | server.py |
| Validation | results/benchmarks/bench_strokeprint_mac_run1.json, page_load_during_48mp_photo_s |
| Status | Fixed, verified |

### SEC-07: EPS uploads would be written to a temporary file and run through Ghostscript

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server / decoding |
| Root cause | Pillow opens any of its 44 formats; EPS hands the file to gs when installed. |
| Impact | Breaks 'never written to disk'; exposes Ghostscript to uploads. |
| Reproduction evidence | Audit reproduction with a stand-in gs binary. |
| Fix | Format allowlist before decoding. |
| Files | server.py |
| Validation | test_only_jpeg_png_and_heic_are_read (EPS case) |
| Status | Fixed, verified |

### SEC-08: Stalled uploads could hold every processing slot (introduced by the first fix, found in review)

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server |
| Root cause | The waiting counter covered the upload as well as processing, and uploads had no deadline. |
| Impact | Eight idle connections turned every other visitor away. |
| Reproduction evidence | Review reproduction: 8 stalled sockets, others got 503. |
| Fix | Uploads have their own cap (16) and a 60-second deadline; a photo joins the processing queue only once it has arrived. |
| Files | server.py |
| Validation | test_stalled_uploads_neither_block_others_nor_last |
| Status | Fixed, verified |

### SEC-09: Any client could end every live session with 100 resets (introduced by the first fix, found in review)

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server |
| Root cause | When full, a reset evicted the least recently used session regardless of use. |
| Impact | Denial of service against people mid-check. |
| Reproduction evidence | Review reproduction: victim session ended after 100 resets. |
| Fix | A full server evicts only a session idle for 2 minutes; otherwise it answers 'full'. |
| Files | server.py |
| Validation | test_a_full_server_ends_only_a_session_left_idle |
| Status | Fixed, verified |

### SEC-10: Slow or idle connections could exhaust the 256 file descriptors macOS allows

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server / operations |
| Root cause | uvicorn sets no timeout before a request completes; the default open-file limit is 256. |
| Impact | A device on the Wi-Fi could take the server offline with about 250 idle connections. |
| Reproduction evidence | Audit reproduction: new connections reset at 260 idle ones. |
| Fix | Open-file limit raised to 10,240 at startup; stalled uploads cut after 60 s; header timeouts belong in the proxy (documented). |
| Files | server.py, docs/deployment.md |
| Validation | Startup code; documented |
| Status | Partially resolved |

### SEC-11: DNS rebinding gave a visited web page same-origin access

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server |
| Root cause | No Host validation on a server bound to all interfaces. |
| Impact | Before sessions: read access to the enrolled crops. |
| Reproduction evidence | Audit reproduction in Chrome with Local Network Access disabled. |
| Fix | Sessions isolate visitors: a rebound page reaches only sessions it opened. |
| Files | server.py |
| Validation | Session tests |
| Status | Partially resolved (residual: it can open sessions) |

### BUG-02: The result showed the page's cached references, not the ones the verdict used

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Page / server |
| Root cause | The check reply carried no reference data. |
| Impact | After an outside change of references, Same could appear beside the person's own crops. |
| Reproduction evidence | Audit reproduction. |
| Fix | The check reply includes the references it scored; the page draws those. |
| Files | server.py, index.html |
| Validation | test_the_verdict_comes_with_the_references_it_used |
| Status | Fixed, verified |

### BUG-03: Start over during an upload: the old photo landed in the new session; a check could crash with 500

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server |
| Root cause | Readiness and session checked before the await, state changed after it. |
| Impact | Wrong state after Start over; misleading errors. |
| Reproduction evidence | evidence/before/probe.json: upload_racing_start_over filled slot 1. |
| Fix | Session looked up again after every await; nothing awaits between that lookup and the change. |
| Files | server.py |
| Validation | test_start_over_while_a_photo_is_uploading_discards_that_photo |
| Status | Fixed, verified |

### BUG-04: The same photo used as all three references was accepted

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Reference checks |
| Root cause | Only a minimum similarity between references was checked. |
| Impact | Genuine signers were then told Different 16.1% of the time instead of 2.2% (audit measurement). |
| Reproduction evidence | Audit reproduction on validation writers. |
| Fix | A maximum similarity from calibration (0.996, the highest between two different signings of a validation writer); above it the slot is named for a retake. |
| Files | quality.py, calibrate.py, server.py, index.html |
| Validation | test_the_same_photo_twice_is_named_as_one_signing, test_two_references_more_alike_than_any_two_signings_are_one_signing_twice |
| Status | Fixed, verified |

### BUG-05: Images thousands of times wider than tall crashed preprocessing (500)

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Preprocessing |
| Root cause | Resize target rounded to zero pixels. |
| Impact | A crash and a misleading 'Could not reach the Mac'. |
| Reproduction evidence | evidence/before/probe.json: extreme_images 500. |
| Fix | At least one pixel in each dimension. |
| Files | preprocess.py |
| Validation | test_an_image_thousands_of_times_taller_than_wide_gets_an_answer |
| Status | Fixed, verified |

### BUG-06: Server errors were reported to the person as a network failure

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Page / server |
| Root cause | Plain-text 500 bodies; the page treated any parse failure as unreachable. |
| Impact | Wrong instructions ('check the Wi-Fi'). |
| Reproduction evidence | evidence/before/ui_audit.json: unprocessable photo showed 'Could not reach the Mac'. |
| Fix | Every error is JSON with an instruction; the page distinguishes server errors, proxy errors, timeouts and network failures. |
| Files | server.py, index.html |
| Validation | test_an_error_on_the_server_is_not_reported_as_a_network_failure |
| Status | Fixed, verified |

### BUG-07: The server could not start without a network

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Server |
| Root cause | lan_address() let OSError escape. |
| Impact | No local use at all when offline. |
| Reproduction evidence | Audit reproduction. |
| Fix | Falls back to a localhost message. |
| Files | server.py |
| Validation | test_no_network_gives_no_lan_address |
| Status | Fixed, verified |

### BUG-08: A failed check left the previous verdict on screen (found in review)

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Page |
| Root cause | The result area was not cleared before a new check. |
| Impact | A stale Same could appear above a new error. |
| Reproduction evidence | Review reproduction. |
| Fix | Result hidden at the start of each check; errors scrolled into view. |
| Files | index.html |
| Validation | Page flow; manual review |
| Status | Fixed |

### SEC-14: Plain HTTP in local mode

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Deployment |
| Root cause | No certificate on a LAN. |
| Impact | Photos visible to someone watching the Wi-Fi. |
| Reproduction evidence | Design. |
| Fix | Accepted for trusted networks; TLS at the proxy for deployments (documented). |
| Files | docs/security.md, docs/deployment.md |
| Validation | Documentation |
| Status | Accepted risk |

### QA-01: Tests never checked the app's verdicts against calibration

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Tests |
| Root cause | The verdict test computed its expectation with the same code it tested. |
| Impact | A wrong rule, beta or operating point would pass. |
| Reproduction evidence | Audit mutation tests. |
| Fix | Consistency test over every validation trial against results/calibration/calibration.json; unit test of the verdict rule with hand-built vectors. |
| Files | tests/test_api.py, tests/test_quality.py |
| Validation | test_app_verdicts_on_validation_writers_give_the_outcome_shares_calibration_reported |
| Status | Fixed, verified |

### QA-02: Start over, refused retakes and the reference checks were untested

| Field | Detail |
|---|---|
| Severity | Medium |
| Component | Tests |
| Root cause | Gaps. |
| Impact | Regressions would pass. |
| Reproduction evidence | Audit mutation tests. |
| Fix | Unit tests of every photo problem and agreement case; API tests of both flows. |
| Files | tests/test_quality.py, tests/test_server.py |
| Validation | New tests |
| Status | Fixed, verified |

### BUG-09: Transparent images were refused as 'no signature'

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Preprocessing |
| Root cause | convert('RGB') dropped alpha without compositing. |
| Impact | Wrong message for signature images with transparent backgrounds. |
| Reproduction evidence | Audit reproduction. |
| Fix | Composited on white; the 145 RGBA dataset images are fully opaque, so none changed. |
| Files | preprocess.py |
| Validation | results/audit/audit.json transparency; results/audit/cache_identity.json |
| Status | Fixed, verified |

### BUG-10: Malformed EXIF or PNG chunks caused 500s

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Server / decoding |
| Root cause | Only some decoder exception types were caught. |
| Impact | Wrong message. |
| Reproduction evidence | Audit reproduction. |
| Fix | Any decoding failure answers 'not a photo I can read'. |
| Files | server.py |
| Validation | test_only_jpeg_png_and_heic_are_read |
| Status | Fixed, verified |

### BUG-11: Pages and server could disagree after a restart, a timeout or overlapping requests

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Page |
| Root cause | The page kept its own state; one boolean drove the progress indicator; no request timeout. |
| Impact | Stale ticks, a 'Working...' that never ended, contradictory messages. |
| Reproduction evidence | Audit reproductions. |
| Fix | Expired sessions clear the page; not-ready replies carry the server's slots; 60 s timeout; per-call progress; calls wait for the latest Start over. |
| Files | index.html, server.py |
| Validation | test_two_tabs_are_independent_and_an_ended_session_says_so |
| Status | Fixed, verified |

### BUG-12: Phone dropping an upload printed a traceback; Ctrl+C hung during a stalled upload

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Server / operations |
| Root cause | ClientDisconnect unhandled; no graceful-shutdown timeout. |
| Impact | Operator confusion. |
| Reproduction evidence | Audit reproductions. |
| Fix | Disconnects answered quietly; shutdown bounded to 10 s. |
| Files | server.py |
| Validation | Code review |
| Status | Fixed |

### BUG-13: Mac idle-sleeps during a session

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Operations |
| Root cause | No power assertion. |
| Impact | The phone loses the server mid-session. |
| Reproduction evidence | Audit: power log. |
| Fix | Documented `caffeinate -i` serve command. |
| Files | README.md, docs/deployment.md |
| Validation | Documentation |
| Status | Fixed (documented) |

### A11Y-02: Status messages and verdicts were not announced (WCAG 4.1.3, AA)

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Page |
| Root cause | No live regions; focus never moved. |
| Impact | Screen-reader users heard nothing. |
| Reproduction evidence | Audit; evidence/before/ui_audit.json. |
| Fix | role=status/alert regions; focus moves to the verdict. |
| Files | index.html |
| Validation | evidence/after/ui_audit.json |
| Status | Fixed, verified |

### A11Y-03: Slot borders had 1.6:1 contrast (WCAG 1.4.11)

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Page |
| Root cause | #ccc on white. |
| Impact | Controls hard to see. |
| Reproduction evidence | Computed. |
| Fix | Border #8c8c8c (3.4:1). |
| Files | index.html |
| Validation | Computed |
| Status | Fixed |

### A11Y-04: No main landmark; small Start over target (WCAG 2.5.8)

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Page |
| Root cause | Markup. |
| Impact | Navigation and tapping harder. |
| Reproduction evidence | evidence/before/ui_audit.json (axe). |
| Fix | main landmark; 44 px button. |
| Files | index.html |
| Validation | evidence/after/ui_audit.json |
| Status | Fixed, verified |

### SEC-12: No security headers; API documentation endpoints exposed

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Server |
| Root cause | Framework defaults. |
| Impact | Defense in depth missing; unused surface. |
| Reproduction evidence | evidence/before/probe.json. |
| Fix | Hash-based CSP, nosniff, no-referrer, frame-ancestors 'none'; /docs, /redoc, /openapi.json removed. |
| Files | server.py |
| Validation | test_the_page_may_run_only_its_own_script_and_style, test_health_and_no_api_documentation |
| Status | Fixed, verified |

### SEC-13: Images up to 179 megapixels were decoded (about 2 GB of memory)

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Server |
| Root cause | Pillow's default bomb limit. |
| Impact | Memory spikes. |
| Reproduction evidence | evidence/before/probe.json: decompression_bombs. |
| Fix | Limit lowered to 100 MP, refused from the header. |
| Files | server.py |
| Validation | test_an_image_with_too_many_pixels_is_refused_before_decoding |
| Status | Fixed, verified |

### QA-03: Calibration helpers untested; tests skipped silently outside the repository root; deprecated test client

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Tests |
| Root cause | Gaps; relative paths; httpx fallback. |
| Impact | False confidence. |
| Reproduction evidence | Audit. |
| Fix | Property tests of bootstrap_threshold and weighted_quantile; tests run from the root; httpx2. |
| Files | tests/, pyproject.toml |
| Validation | New tests |
| Status | Fixed, verified |

### QA-04: Test and held-out writers could be scored again silently

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Evaluation |
| Root cause | No guard. |
| Impact | Test results could steer later changes. |
| Reproduction evidence | Audit. |
| Fix | evaluate refuses a second scoring. |
| Files | evaluate.py |
| Validation | Manual run: refused |
| Status | Fixed, verified |

### DOC-01: Documentation claims not supported by their cited files (grey-level shortcut, weighting, operating-point timing, copy check, outcome table)

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Documentation |
| Root cause | Overwritten evidence; loose wording. |
| Impact | Misleading readers. |
| Reproduction evidence | Audit and review. |
| Fix | Rewritten to cite what the files contain; outcome table uses the triples the service accepts. |
| Files | README.md, docs/ |
| Validation | Review |
| Status | Fixed |

### ML-01: The paper estimate resamples bilinearly where area averaging was intended

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Preprocessing |
| Root cause | cv2.resize(src, size, INTER_AREA) passes INTER_AREA as dst. |
| Impact | Slightly different paper estimate than designed; training, calibration and evaluation are consistent with it. |
| Reproduction evidence | Checked: positional call equals the default bilinear result. |
| Fix | Not fixed: it changes every canonical image after test scoring; batched with the next retraining. |
| Files | preprocess.py |
| Validation | - |
| Status | Open (documented) |

### ML-02: A dark object on the sheet inflates the stroke width and can drop small dots

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Preprocessing |
| Root cause | Mean-based stroke width. |
| Impact | Dots or letters lost silently. |
| Reproduction evidence | Audit reproduction. |
| Fix | Cost now bounded by the cap; a robust width changes canonical images and waits for retraining. |
| Files | preprocess.py |
| Validation | - |
| Status | Open (documented) |

### REV-01: Review fixes to the page: drops during Start over, proxy errors, expired sessions, concurrent uploads, copy label

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Page |
| Root cause | Edge states. |
| Impact | Wrong or missing messages. |
| Reproduction evidence | Change review. |
| Fix | Calls wait for the latest Start over; non-JSON replies classified; expired sessions clear the page; per-slot progress kept; duplicate-signing label. |
| Files | index.html, server.py |
| Validation | Page tests |
| Status | Fixed |

### REV-02: 500 replies bypassed security headers and logs; Docker startup message pointed at the container IP; non-numeric slots got 422

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Server |
| Root cause | Handler placement; defaults. |
| Impact | Minor. |
| Reproduction evidence | Change review. |
| Fix | Errors handled in the middleware; explicit --host prints the bound address; slot validated as text. |
| Files | server.py |
| Validation | test_health_and_no_api_documentation |
| Status | Fixed, verified |

### REV-03: Benchmark hung when its server failed; max_outline taken over images the app never checks

| Field | Detail |
|---|---|
| Severity | Low |
| Component | Tooling / calibration |
| Root cause | Edge cases. |
| Impact | Misleading tooling. |
| Reproduction evidence | Change review. |
| Fix | Benchmark stops with the server's error; max_outline over images without edge contact, with the image recorded. |
| Files | bench.py, calibrate.py |
| Validation | results/calibration/calibration.json max_outline_image |
| Status | Fixed |

## 9. Security testing

Black-box probes of the running server before and after the changes, with synthetic photos
and the audit's crafted files (`evidence/before/probe.json`, `evidence/after/probe.json`):

| Test | Before | After |
|---|---|---|
| Another device reads the enrolled reference crops | 200, 2 crops returned | 409, none |
| Cross-site request replaces a reference | Accepted | 409, refused |
| Upload still arriving when Start over is pressed | Lands in the new session | 409, dropped |
| `/docs`, `/redoc`, `/openapi.json` | 200 | 404 |
| Security headers (CSP, nosniff, referrer policy) | None | All present; CSP allows only the page's own hashed script and style |
| 1 x 5000 px image | 500, plain text | "shows no signature" |
| 144 MP PNG of 169 KB | Decoded; server memory peaked at 2.2 GB | "too large", refused from the header |
| 256 MB body | Read into memory | "too large", refused before reading |
| JPEG of 10,000 scans (308 KB) | 12.8 CPU s (audit measurement) | Refused before decoding |
| Image of thick bars (15 KB) | Up to 70 CPU s (audit measurement) | Answered in 0.32 s ("shows the edge of the paper") |
| JPEG 2000, TIFF files | Decoded (0.66 s for the 28 KB JPEG 2000) | Refused before decoding |
| Page load during a 48 MP photo | 0.12 s | 0.002 s |
| Verdicts for the three synthetic queries | Same / Different / Not sure | Same / Different / Not sure (unchanged) |

Static and supply-chain checks: `uv audit` found no known vulnerabilities in the locked
dependencies before and after (`evidence/before/uv_audit.json`, CI runs it on every push).
Secrets: the repository history was searched for credentials, keys and tokens before publication
(section 14). Automated security regression tests are in `tests/test_server.py` and
`tests/test_page.py` (section 11). The threat model and the residual risks are in
`docs/security.md`.

## 10. Performance before and after

Measured with `python -m strokeprint.bench`, which starts the server, sends synthetic photos
(a drawn pen trace, 14.6 px stroke width after shrinking, inside the training data's range) and
writes `results/benchmarks/bench_<name>.json`. Two runs per version, interleaved, on the development Mac;
the original code was measured from a checkout of commit f8f49fa with its own frozen thresholds.
The container was measured through Docker's 4-CPU VM. Load average during the runs: 8 to 18
(other workloads on the machine).

![Time to answer one photo](images/latency.svg)

![Throughput](images/throughput.svg)

![Memory](images/memory.svg)

| Measure | Before (run 1 / run 2) | After (run 1 / run 2) | Container (CPU) |
|---|---|---|---|
| 12 MP JPEG, median s | 0.251 / 0.202 | 0.214 / 0.196 | 0.396 |
| 12 MP HEIC, median s | 1.184 / 0.853 | 0.872 / 0.779 | 1.100 |
| 48 MP JPEG, median s | 0.449 / 0.305 | 0.303 / 0.277 | 0.633 |
| First photo after start, s | 0.781 / 0.356 | 0.263 / 0.236 | 0.504 |
| Photos per second, 1 page | 5.050 / 4.860 | 4.612 / 4.831 | 2.591 |
| Photos per second, 8 pages | 4.337 / 4.857 | 4.962 / 4.929 | 2.310 |
| p95 latency with 8 pages, s | 2.094 / 1.682 | 1.632 / 1.627 | 4.459 |
| Page load during a 48 MP photo, s | 0.086 / 0.153 | 0.001 / 0.001 | 0.008 |

Findings:

- Per-photo time and throughput did not change beyond run-to-run noise: none of the changes
  touches the work done per photo for real signatures. A first benchmark with a bold synthetic
  font (42 px strokes, wider than any real signature) showed the fixed version two to three times
  faster; that came from the stray-mark cap acting on the unrealistic strokes, so the benchmark
  photo was redrawn and those results discarded.
- The first photo after start is faster with the warm-up pass (0.25 s mean against 0.57 s).
- The page and health checks stay responsive while a photo is processed (0.001 to 0.003 s
  against 0.09 to 0.15 s), because image work moved off the event loop.
- With 8 pages sending photos at once, nothing was turned away and nothing failed (0
  errors in all runs); photos are processed one at a time, so the 95th-percentile wait grows with
  the number of pages (about 1.6 s with 8).
- Memory stays bounded over 150 photos (before: 1049 to 639 MB | before, run 2: 1337 to 680 MB | after: 1357 to 1258 MB | after, run 2: 1500 to 716 MB); the variation between runs is the allocator.
- The container answers a 12 MP JPEG in 0.4 s on 4 CPU cores without a GPU, about 2.3 to 2.6
  photos per second.

## 11. Automated tests and coverage

| Suite | Before | After |
|---|---|---|
| Tests | 54 | 109 |
| Result | 54 passed | 109 passed (`evidence/after/pytest.txt`) |
| Lint | ruff clean | ruff clean, including the report scripts |
| Dependency audit | 0 known vulnerabilities | 0 known vulnerabilities |

New and changed test files: `tests/test_server.py` (sessions, eviction, cross-site requests,
races, limits, formats, scan limit, errors, headers), `tests/test_page.py` (Chrome: keyboard-only
flow, error messages, independent tabs, stalled uploads), `tests/test_quality.py` (every photo
problem, agreement and copy cases, outline, the verdict rule), additions to `tests/test_metrics.py`
(weighted quantile, bootstrap threshold) and `tests/test_api.py` (the app's answers against the
calibration report on every validation trial). In CI, without weights or data, the server and page
tests run against an untrained stand-in model.

Coverage of `strokeprint/` by the full suite (`evidence/after/coverage.txt`): 50% of statements
overall; the service path is covered closely (quality 100%, preprocess 98%, verify 98%, server
89%, model 84%), the batch tools that run on the full dataset much less (evaluate 45%, data 37%,
train 29%, calibrate 23%, bench 0%).

Security regression tests: every High and Critical finding and each Medium finding in the server
has a test named in the issue register; all pass.

## 12. Data integrity, model bundle and licensing

There is no database: the service stores nothing about people, so schemas, migrations, tenant
isolation and backups of user data do not apply. What must stay consistent is the chain from a
dataset image to a verdict: the canonical-image cache, the model, and the thresholds. The audit
changed `preprocess.py`, which breaks that chain by design (every reader checks its hash), so the
chain was rebuilt and checked end to end.

| Check | Result | Evidence |
|---|---|---|
| Canonical images of the dataset after the preprocessing change | 29,552 compared, 0 changed | `results/audit/cache_identity.json` |
| Widest stroke in any collection, against the 22 px cap | 21.32 px (UTSig) | `results/audit/audit.json`, `stroke_width_px` |
| Dataset images with an alpha channel, against compositing on white | 145, none see-through | `results/audit/audit.json`, `transparency` |
| Near-duplicate pairs that link writers in the splits | Unchanged (1 pair) | `results/audit/audit.json` |
| Recalibration of the installed model | Rule, beta, agreement limit, photo limits, all four operating points, the photo sweeps and the choice of 2% identical to the frozen calibration; new: `copy_limit` 0.996, `max_outline` 0.218 | `results/calibration/calibration.json`, `weights/thresholds.json` |
| CPU bundle for the container | Thresholds within 0.000002 of the GPU bundle; validation outcome shares identical to four decimals | `results/calibration/calibration_weights-cpu.json` |
| The app's answers against the calibration report | Outcome shares on every validation trial reproduced within 0.001 | `test_app_verdicts_on_validation_writers_give_the_outcome_shares_calibration_reported` |
| Second scoring of test writers | Refused by the evaluation tool | `strokeprint/evaluate.py` |

Because every canonical image and every frozen threshold is unchanged, the test and held-out
results scored before the audit describe the deployed service exactly. The 150 x 220 and
155 x 220 caches used only by the SigNet baselines were not rebuilt (to keep the machine's load
light); every reader refuses them until they are rebuilt.

Licensing of the data and the model is covered in `docs/model.md` (Licensing): the trained
weights derive from collections licensed for research and non-commercial use and are not
distributed; a commercial launch requires a model retrained on commercially licensed data.

## 13. Interface and accessibility

The interface was redesigned as one product with a consistent visual system (system font,
one accent colour, status colours always paired with an icon and words, 12 to 14 px radii,
cards for the two steps), a wordmark and favicon, and copy rewritten as instructions.

<div class="shots">
<img src="images/before_03_query_same_hand.png" width="240" alt="Before">
<img src="../images/phone-same.png" width="240" alt="After">
</div>

Before (left) and after (right), at phone size, with the same synthetic signatures.

| Area | Change |
|---|---|
| Structure | Two numbered steps; the check step is visible from the start with a hint until the references agree. |
| States | Each slot shows empty, reading (spinner), usable, or the problem; a duplicate signing is labelled as such. |
| Feedback | A status pill stays in view during every call; errors appear in one notice area and scroll into view; a failed check clears the previous verdict. |
| Verdict | A card with icon, word and explanation; the cleaned query and the references it was compared with. |
| Desktop | Three reference columns, drag and drop, size-capped result images. |
| Trust | "How it works" and a privacy line in the footer. |
| Accessibility | Keyboard-operable controls with visible focus, live regions, focus moved to the verdict, a main landmark, 44 px targets, 3.4:1 control borders; axe-core: 0 violations in every state (`evidence/after/ui_audit.json`), against 2 best-practice issues before. |

Not tested: the redesigned page on a physical iPhone (Safari) and with VoiceOver; the page tests use
Chrome at phone size.

## 14. Infrastructure and deployment

| Area | Before | After |
|---|---|---|
| Packaging | `uv sync` only | Locked dependencies with CPU-only torch on Linux; Docker image (non-root user, health check, no data or weights inside) |
| Runtime hardening | None | Compose: read-only root filesystem, all capabilities dropped, `no-new-privileges`, 3 GB memory and 4 CPU limits, port bound to 127.0.0.1 |
| Configuration | Port only | `--host`, `--port`; model bundle mounted per device (`weights/` for mps, `weights-cpu/` for CPU) |
| Health | None | `GET /healthz`; model loaded before the server answers |
| Logs | Nothing | One line per request: method, path, status, milliseconds; no addresses, photos or verdicts |
| Shutdown | Hung while an upload stalled | Bounded to 10 seconds |
| Startup | Crashed without a network; raw tracebacks for a missing model or a busy port | Clear one-line messages; open-file limit raised to 10,240 |
| CI | None | GitHub Actions: lint, tests (server and page tests on a stand-in model), `uv audit`, image build; actions pinned by commit, base images by digest |
| Deployment guide | None | `docs/deployment.md`: bundles, container, TLS proxy configuration, operations, checklist |

Backups and disaster recovery: the service holds no user data, so the only assets are the model
bundles and the training runs. They must be included in the machine's backups; a lost bundle is
rebuilt by recalibration, a lost model by retraining (`docs/deployment.md`).

## 15. Modified files

| Area | Files |
|---|---|
| Service | `strokeprint/server.py` (sessions, limits, worker thread, headers, logs, health), `strokeprint/verify.py` (warm-up, outline measurement, copy limit), `strokeprint/quality.py` (paper-edge and copy checks), `strokeprint/static/index.html` (redesign, accessibility, session handling) |
| Model pipeline | `strokeprint/preprocess.py` (resize guard, stray-mark cap, transparency), `strokeprint/calibrate.py` (device and bundle options, two new limits), `strokeprint/evaluate.py` (single-scoring guard), `strokeprint/data.py` (audit: stroke width, transparency), `strokeprint/bench.py` (new) |
| Tests | `tests/conftest.py`, `tests/test_server.py`, `tests/test_page.py`, `tests/test_quality.py` (new); `tests/test_api.py`, `tests/test_metrics.py` (extended) |
| Deployment | `Dockerfile`, `.dockerignore`, `compose.yaml`, `.github/workflows/ci.yml` (new); `pyproject.toml`, `uv.lock` (CPU torch on Linux, httpx2, Playwright) |
| Documentation | `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `LICENSE`; `docs/model.md`, `docs/architecture.md`, `docs/api.md`, `docs/security.md`, `docs/deployment.md`, `docs/experiments.md`; removed: the course brief and the coursework log |
| Evidence | `results/benchmarks/bench_*.json`, `results/audit/cache_identity.json`, `results/calibration/calibration*.json`, `docs/report/` |

The package was renamed from `sigcheck` to `strokeprint` (the old name collides with Microsoft
Sysinternals Sigcheck).

## 16. Readiness scorecard

Scores are judgements on the evidence above, out of 100. Database integrity does not apply (the
service stores no data), so its weight is removed and the others are normalized over 96%.

| Category | Weight | Score | Evidence | What keeps it from scoring higher |
|---|---|---|---|---|
| AI/ML engineering | 12% | 72 | Writer-independent embedding, calibrated abstention, hash-locked bundles, reproducible recalibration | Skilled EER 6 to 20%; no phone-photo evaluation |
| Data science and evaluation rigor | 10% | 85 | Writer-disjoint splits, held-out collection, writer bootstrap, test scored once and guarded | CEDAR forgers unidentified; one development machine |
| Security | 12% | 78 | Sessions, CSRF, CSP, input limits, 13 probe checks, regression tests, dependency audit | Local mode is HTTP; rate limits and header timeouts rely on a proxy |
| Functionality | 8% | 82 | Full flow tested end to end; function unchanged | Accuracy measured on scans only |
| Code quality | 7% | 85 | Small modules, lint clean, comments explain why | Two known preprocessing defects await retraining |
| Architecture | 7% | 80 | Simple monolith, worker thread, bounded queues | Sessions live in one process |
| Performance | 7% | 75 | 0.2 s per 12 MP photo, about 5 photos/s, responsive page | One photo at a time per process |
| Scalability | 4% | 45 | Bounded memory and sessions | No horizontal scaling without sticky sessions |
| Reliability | 5% | 72 | Health check, restart policy, bounded shutdown, timeouts, error messages | No external monitoring or alerting configured |
| Testing quality | 6% | 80 | 109 tests, end-to-end, consistency against calibration, CI | 50% statement coverage overall |
| UI/UX | 4% | 80 | Coherent redesign, every state has a message | Not tested on a physical phone after the redesign |
| Accessibility | 2% | 82 | Keyboard flow, live regions, 0 axe violations | No manual screen-reader test |
| SaaS business functionality | 3% | 15 | Documented API, health, sessions | No accounts or billing, by decision (licence) |
| Privacy | 2% | 85 | Nothing stored, no personal data in logs | No legal review |
| Deployment readiness | 3% | 78 | Container, Compose hardening, guide; CI passed on its first run on GitHub (lint, tests, audit, x86-64 image build) | TLS proxy not bundled |
| Maintainability | 4% | 85 | Docs, engineering record, contributing guide | |
| Database integrity | 4% | n/a | No database | |
| **Overall (normalized)** | | **76** | | |

## 17. Remaining risks and unresolved issues

| Risk | Severity | Status and mitigation |
|---|---|---|
| Accuracy on phone photos is unmeasured | High (product) | Open. Every figure is on scans. A field evaluation with consenting volunteers, including forgery attempts, is required before relying on the answers. |
| Training data licence forbids commercial use | High (legal) | Open. The model is not distributed; a commercial launch needs retraining on commercially licensed data. |
| Skilled forgeries accepted 2.2% of the time on test writers, 3.9% on the held-out collection | Medium | Inherent; documented. The answer is a second opinion. Rates are per attempt and retries are not limited. |
| Plain HTTP in local mode | Medium | Accepted for trusted networks; TLS at the proxy for any deployment. |
| No per-client rate limiting; slow uploads hold a queue slot | Medium | Mitigated by the 8-photo queue and the 10,240 descriptor limit; rate limits and timeouts belong in the proxy. |
| DNS rebinding can open sessions on a local server | Low | Mitigated: sessions isolate visitors; it can at most push the oldest of 100 sessions out. |
| A dark object lying on the sheet can make preprocessing drop small dots | Low | Documented; a fix changes canonical images and needs retraining. |
| The paper estimate resamples bilinearly where area averaging was intended | Low | Documented; fixing it changes every canonical image after the test scoring. |
| Signatures as personal or biometric data under the GDPR | Legal | Not a technical question: a deployment for others needs a lawful basis, a privacy notice and possibly a DPIA. |
| Trademark | Legal | "Strokeprint" had no exact match on PyPI or GitHub; formal clearance not done. |

## 18. Required manual actions and external dependencies

- Collect phone photos from consenting people (genuine and practised forgeries) and run a field
  evaluation; report counts with confidence bounds.
- For any commercial use: obtain commercially licensed training data and retrain; legal review
  of the GDPR position (lawful basis, privacy notice, DPIA) and a trademark search.
- For a public deployment: a domain, a host, and a TLS proxy (configuration in
  `docs/deployment.md`); calibrate a CPU bundle where `data/` is available and copy it to the host.
- Back up `weights/`, `weights-cpu/` and `runs/` (Time Machine or equivalent).
- On GitHub: enable private vulnerability reporting and branch protection on `main` requiring CI.

## 19. Recommended future work

1. Field evaluation on phone photos, then camera simulation in training if it shows a gap.
2. Retrain on commercially licensed data; with it, fix the two known preprocessing defects
   (bilinear paper estimate, mean-based stroke width).
3. A robust stroke-width estimate (median per component) so objects on the sheet cannot remove
   dots.
4. Rate limiting per client at the proxy, and an optional request read timeout in the server.
5. If accounts are ever needed: a separate identity provider and a database of sessions only,
   never of signatures.

## 20. Production deployment checklist

- [ ] Model bundle calibrated on the serving device; calibration report kept.
- [ ] `docker compose up --build -d`; `docker compose ps` shows healthy.
- [ ] TLS proxy in front, HTTP redirected; body limit 33 MB; header and body timeouts; rate limit.
- [ ] One instance, or sticky sessions.
- [ ] Logs collected; alert on failed health checks; restart policy kept.
- [ ] Use is non-commercial; visitors are told what happens to their photos.
- [ ] CI green on the deployed commit; `uv audit` clean.

## 21. Release recommendation

**CONDITIONAL GO** for a non-commercial, self-hosted deployment, as decision support, under
these conditions: it runs behind a TLS proxy with body limits, header timeouts and rate limits
(`docs/deployment.md`); users are told that answers are a second opinion and what happens to their
photos; and a field evaluation on phone photos is planned.

**NO-GO** for a paid service. The model is trained on data licensed for research and
non-commercial use, and nothing has been measured on phone photos. Both have to change first:
retrain on commercially licensed data, evaluate on phone photos from consenting people, and obtain
legal review of the personal-data position.

Release gates: no unresolved Critical or High issue (met); critical journeys pass (met, end to end
in Chrome); tests pass (met, 109 locally; CI green on GitHub); builds succeed (met, the image builds for arm64 and x86-64 and runs healthy);
ML results reproducible (met, byte-identical inputs and thresholds); visitor isolation verified
(met, session tests); sensitive data protected (met: nothing stored, no personal data in logs);
monitoring, backup and recovery (partly met: health checks and restart policy, no external
monitoring; backups cover the model only, as there is no user data).
