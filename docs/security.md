# Security and privacy

Strokeprint handles photos of people's signatures. The design goal is that the server holds as
little as possible, for as short a time as possible, and that one visitor can neither see nor
change another's references. This page is the threat model, the controls that answer it, the
tests that check them, and what remains.

## Threat model

| | |
|---|---|
| Assets | Uploaded photos and their cleaned crops and embeddings (personal data; a signature identifies a person); the integrity of verdicts; the service staying available; the model and thresholds (trained on data licensed for research use). |
| Trust boundaries | The browser and the server (HTTP on a local network, HTTPS behind a proxy in a deployment); the server and the image decoders, which parse untrusted bytes; the container and the host. |
| Actors | Another visitor of the same server; another device on the same Wi-Fi in local use; a web page the person visits while the app is open (cross-site requests, DNS rebinding); someone who can watch the network; an upload crafted to exhaust the server. |
| Assumptions | The operator controls the machine and the model bundle. Local use is on a network the operator trusts, or the phone's own hotspot. A deployment sits behind a reverse proxy that terminates TLS. |

## Controls

| Threat | Control | Checked by |
|---|---|---|
| Reading or changing someone else's references | Every page load starts its own session with a random 128-bit token, kept in the page's memory and sent in the `X-Session` header. Calls without a live token get 409 and no reference data. | `test_another_device_or_an_old_page_can_neither_read_nor_change_the_references`, `test_sessions_are_independent` |
| Cross-site requests | Opening a session needs the custom `X-Session` header, which another site's page cannot send without a CORS preflight; the server answers no preflight. | `test_a_page_on_another_site_cannot_open_or_end_a_session` |
| A photo landing in a session that was started over | The session is looked up again after each `await`; nothing awaits between that lookup and the change. | `test_start_over_while_a_photo_is_uploading_discards_that_photo` |
| Script injection and framing | Content-Security-Policy allows only the page's own inline script and style (by hash), images as `data:` URLs and requests to the same origin; `frame-ancestors 'none'`; `nosniff`; `no-referrer`. All dynamic text is set with `textContent`. | `test_the_page_may_run_only_its_own_script_and_style`; the page tests run with the policy enforced |
| Unused attack surface | No API documentation endpoints. Only JPEG, PNG and HEIC are opened, from the header, before any decoding; EPS (Ghostscript), TIFF, JPEG 2000 and the rest are refused. | `test_health_and_no_api_documentation`, `test_only_jpeg_png_and_heic_are_read` |
| Memory and slot exhaustion | Bodies over 32 MB are refused before they are read; images over 100 MP are refused from the header; one photo is decoded at a time; at most 16 uploads arrive at once, each within 60 seconds; at most 8 arrived photos wait; at most 100 sessions of three cleaned images each, and a full server ends only a session idle for 2 minutes. | `test_a_body_larger_than_any_phone_photo_is_refused`, `test_an_image_with_too_many_pixels_is_refused_before_decoding`, `test_a_busy_server_turns_photos_away`, `test_a_full_server_ends_the_least_recently_used_session` |
| CPU exhaustion by crafted images | JPEGs with more than 64 scans are refused before decoding; the stray-mark search in preprocessing is capped, so an image of thick bars no longer keeps it busy. | `test_a_jpeg_of_too_many_scans_is_refused_before_decoding`; before and after timings of the audit's crafted files in `docs/report/evidence/` |
| Errors leaking internals | Every failure reaches the page as a short message that says what to do; tracebacks stay in the server's terminal. | `test_an_error_while_processing_a_photo_comes_back_as_a_message`, `test_an_error_on_the_server_is_not_reported_as_a_network_failure` |
| Photos written to disk | The photo is the raw request body (multipart would spool it to a temporary file) and stays in memory; no format that Pillow hands to an external program is opened. | Code: `server.read_body`, `server.FORMATS` |
| Personal data in logs | One line per request: method, path, status and time. No addresses, photos or verdicts. | Code: `server.headers_and_log` |
| Tampered or mismatched model | Checkpoints load with `torch.load(weights_only=True)`. Thresholds carry the hash of the weights, the hash of `preprocess.py` and the device; the server refuses any mismatch. | `test_verifier_refuses_thresholds_from_other_weights_or_preprocessing` |
| Container escape and persistence | The image runs as an unprivileged user; Compose adds a read-only root filesystem, no capabilities, `no-new-privileges`, and memory and CPU limits. | `compose.yaml` |
| Supply chain | Dependencies are locked (`uv.lock`) and audited in CI (`uv audit`); base images are pinned by digest; CI actions are pinned by commit. | `.github/workflows/ci.yml` |

## What remains

- **Local use is plain HTTP.** On a Wi-Fi network, someone who can watch it can see the photos.
  Use a network you trust or the phone's hotspot; a deployment terminates TLS at the proxy.
- **No per-client rate limits.** Any client can keep the server busy within the queue and upload
  limits, and can open sessions until the server is full, which then turns newcomers away for a
  few minutes (it cannot end sessions in use). Put rate limits in the reverse proxy
  (`docs/deployment.md`).
- **Connections that never finish their request headers are not closed by the server** (an upload
  that stalls is cut after 60 seconds). Local use raises the open-file limit to 10,240, so this
  takes thousands of connections; a deployment relies on the proxy's header timeout.
- **DNS rebinding** lets a page the person visits open sessions of its own on a local server; it
  cannot reach other sessions.
- **Retries.** Error rates are per attempt; someone who signs again and again multiplies their
  chance of a forgery being accepted. The server does not limit checks per session.
- **The verdict is a second opinion.** On test writers about 2 in 100 skilled forgeries were
  accepted per attempt, and nothing was measured on phone photos (README, Accuracy and Limitations).
- **Decoders are third-party C code** (libjpeg-turbo, zlib, libheif). Keep dependencies current;
  CI audits them on every push.

## Privacy

Nothing about a person is stored: no accounts, no database, no files. A session's references
are in the server's memory until Start over, 15 idle minutes, or a restart. The model was trained
on public research datasets and never on the people who use the app.

The training data's terms restrict it to research and non-commercial use, and the model is
derived from it, so a deployment must be non-commercial. A signature used to identify a person
can be personal or biometric data under laws such as the GDPR; anyone deploying Strokeprint for
other people needs a lawful basis, a privacy notice and, where required, a data protection impact
assessment. Those are legal questions and are not settled by the controls above.
