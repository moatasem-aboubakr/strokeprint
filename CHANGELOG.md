# Changelog

## 0.2.0, 2026-12-07

Production hardening after an independent audit (`docs/report/`).

- Sessions: every page gets its own session token; requests without a live token get no
  reference data. Several people can use one server at once; sessions end after 15 idle minutes.
- Cross-site requests, framing and script injection blocked (custom-header sessions, Content
  Security Policy, `nosniff`, `frame-ancestors 'none'`).
- Uploads limited to JPEG, PNG and HEIC, 32 MB, 100 megapixels and 60 seconds; JPEGs with more than 64 scans
  refused; photos processed in a worker thread, one at a time, with at most 8 waiting.
- New photo check: a sheet photographed on a desk, whose edge would otherwise be read as the
  signature. New reference check: two references more alike than two different signings, most
  likely one signing photographed twice.
- Preprocessing no longer crashes on extreme aspect ratios, caps the cost of stray-mark removal,
  and reads transparent images on white; dataset images are unchanged.
- Every failure reaches the page as an instruction; keyboard and screen-reader access; request
  timeouts; a redesigned interface.
- Container image (CPU, non-root, read-only), Compose file, CI, health endpoint, request logs
  without personal data, CPU calibration bundles.

## 0.1.0

First version: the model, its evaluation and calibration, and the web page.
