# Architecture

Strokeprint is one Python package, `strokeprint/`, used two ways: an offline pipeline that builds the
model and its thresholds from public signature datasets, and a small web service that uses them.
One function, `preprocess`, turns every image (dataset scan or phone photo) into the model's
input in both, so what the service sees is what the model was trained and calibrated on.

```mermaid
flowchart LR
  subgraph offline["Offline pipeline (this Mac, data/ never leaves it)"]
    raw["data/raw<br/>6 public datasets"] --> manifest["data.py manifest<br/>dedupe by SHA-256"]
    manifest --> cache["data.py cache<br/>preprocess, hash-locked"]
    cache --> splits["data.py splits<br/>writer-disjoint 60/20/20,<br/>SOHI held out"]
    splits --> train["train.py<br/>ResNet-34, triplet loss"]
    train --> evaluate["evaluate.py<br/>EER, writer bootstrap"]
    train --> calibrate["calibrate.py<br/>rule, thresholds,<br/>photo limits"]
    calibrate --> bundle[("model.pth +<br/>thresholds.json")]
  end
  subgraph service["Web service (strokeprint.server)"]
    page["static/index.html"] -- "photo, X-Session" --> api["FastAPI endpoints"]
    api --> sessions[("sessions in memory<br/>3 references each")]
    api --> worker["worker thread, one photo at a time:<br/>decode, preprocess, checks, embed"]
    worker --> verifier["verify.py Verifier"]
  end
  bundle --> verifier
```

## Modules

| Module | Job |
|---|---|
| `preprocess.py` | Decode JPEG, PNG, TIFF or HEIC with the EXIF rotation applied; flatten the lighting per colour channel; separate ink from paper relative to the image's own noise; drop specks; crop to the ink; fit a binary ink mask into a 224 x 448 canvas with an exactly zero background; return measurements for the photo checks. |
| `data.py` | Manifest of the datasets, the audit, writer splits and fixed evaluation trials. |
| `model.py` | The embedding network: a backbone (ResNet-34 for the app) and a linear head to a 256-dimensional unit vector. Checkpoints load with `weights_only=True`. |
| `cache.py` | Canonical image cache with preprocessing and shape checks. |
| `losses.py` | Triplet, co-tuplet and contrastive losses. |
| `train.py` | Writer-balanced batches, triplet loss on cosine distance with forgeries only as negatives, frozen-backbone warm-up then fine-tuning. |
| `metrics.py` | Metrics (EER, acceptance at a target, writer bootstrap, paired bootstrap, Clopper-Pearson bound). |
| `evaluate.py` | Trial scoring, validation and model comparison. |
| `calibrate.py` | Everything the app decides with, computed on validation writers: the combination rule, the agreement limit, `t_accept` and `t_reject` per operating point, and the photo limits from degradation sweeps. Writes `thresholds.json` with the hashes of the weights and of `preprocess.py` and the device. |
| `quality.py` | The photo problems and their messages (including the outline of a sheet photographed on a desk), and the agreement check on three references (including two references more alike than any two signings in calibration). |
| `verify.py` | Loads a bundle and refuses it if the weights, the preprocessing or the device differ from what calibration used; embeds photos; gives verdicts. |
| `server.py` | Sessions, upload limits, the three API calls, the page, health, security headers and request logs. |
| `bench.py` | Measures a running server (latency, several pages at once, memory) with synthetic photos. |
| `static/index.html` | The server embeds `styles.css` and `app.js` at startup and hashes both for the content security policy. |

## A request

```mermaid
sequenceDiagram
  participant P as Page
  participant S as server.py (event loop)
  participant W as worker thread (one at a time)
  P->>S: POST /api/reset (X-Session: previous token)
  S-->>P: new token (previous session ended)
  P->>S: POST /api/reference/2 (raw image bytes, X-Session)
  S->>S: look up the session (409 if none)
  S->>S: admit if fewer than 8 photos waiting (503 otherwise)
  S->>W: body (at most 32 MB)
  W->>W: decode (at most 100 MP), preprocess, photo checks, embed
  W-->>S: cleaned image and embedding, or the problem
  S->>S: look up the session again, then store the reference (no await in between)
  S-->>P: crops of the three slots, agreement message, ready
```

Concurrency. The endpoints are `async` and run on one event loop. Photo work runs in a worker
thread under one lock, so the model, the CPU and the memory of a decode are used by one photo at a
time while the loop keeps answering the page, health checks and Start over. The session is looked
up again after every `await`, and nothing awaits between that lookup and the change to the
references, so a Start over during an upload or during processing ends the session and the photo
is dropped instead of landing in a new session.

Sessions. Start over creates a session with a random 128-bit token and ends the one whose token
it was sent with. A session holds three references (cleaned image and embedding) and ends after
15 idle minutes; when 100 sessions are live, the least recently used one ends. Nothing is written
to disk: the photo arrives as the raw request body rather than multipart, because multipart
parsing spools uploads over 1 MB to a temporary file.

## API

The page and any other client use the same JSON API: a session token from `POST /api/reset`,
three reference photos, then the photo to check. Every call, reply and error is in
[api.md](api.md).

## Decisions

| Decision | Why |
|---|---|
| One canonical preprocessing function, hash-locked | The same bytes reach the model in training, evaluation, calibration and the app; a changed `preprocess.py` makes stale caches and thresholds refuse to load instead of silently shifting scores. |
| Binary ink mask, zero background | In the datasets, paper and ink grey level separate genuine from forged by scanner and pen, not by hand (`results/audit/audit.json`); in photos they follow the lighting. |
| Three outcomes from two calibrated thresholds | Accepting a forgery is the worse error. `t_accept` holds skilled-forgery acceptance on validation writers to the target with a bootstrap margin; the band below it is Not sure, which asks for a new signing. |
| Score = mean similarity - 0.5 x reference agreement | Calibration chose it over the plain mean beyond writer-bootstrap noise (`results/calibration/calibration.json`): writers who sign inconsistently are not held to the bar of those who sign like a stamp. |
| Sessions in memory, no database | Nothing about a person has to persist for the job, so nothing does; there is no data to breach, export or delete. |
| A modular monolith in one process | One model, one photo at a time: a queue, a second service or a database would add failure modes without adding capacity on one machine. Several machines can run behind a load balancer only with sticky sessions (sessions live in one process). |
| Thresholds per device | Embeddings move slightly between mps and cpu; each bundle is calibrated on the device that serves it (`--device`), and the server refuses a mismatch. |
