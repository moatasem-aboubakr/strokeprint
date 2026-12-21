"""Measure the server: start-up, photo latency, several pages at once, memory, responsiveness.

python -m strokeprint.bench --name <name> starts this package's server on a free local port,
measures it, stops it and writes results/benchmarks/bench_<name>.json. To measure another checkout, put it
first on PYTHONPATH, run this file by its path and name its package with --package. --url
measures a server that is already running, such as the Docker container; memory is then not
measured.
The photos are synthetic (a drawn pen trace on lit, noisy paper): no signature data is used.
"""

import argparse
import importlib
import json
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image

pillow_heif.register_heif_opener()

RESULTS = Path("results/benchmarks")
REPEATS = 7
SOAK_PHOTOS = 150
PAGES = (1, 2, 4, 8)
PHOTOS_PER_PAGE = 4


def phone_photo(width: int = 4032, height: int = 3024) -> np.ndarray:
    """RGB photo of a signature-like pen trace (loops, a wave and an underline) spanning two
    thirds of the width, under warm, uneven light with sensor noise. The pen is about 12 px wide
    once preprocessing shrinks the photo, like a ballpoint signature that fills the frame; the
    widest strokes in the training data are 21.32 px (results/audit/audit.json)."""
    ink = np.full((height, width), 255, np.uint8)
    x0, x1, y0, y1 = 0.17 * width, 0.83 * width, 0.36 * height, 0.62 * height

    def at(u: float, v: float) -> tuple[int, int]:
        return round(x0 + u * (x1 - x0)), round(y0 + v * (y1 - y0))

    t = np.linspace(0.0, 1.0, 600)
    wave = np.array([at(0.22 + 0.7 * s, 0.5 - 0.35 * np.sin(5 * np.pi * s)) for s in t], np.int32)
    loop = np.array([at(0.1 + 0.09 * np.cos(a), 0.45 + 0.5 * np.sin(a)) for a in 2 * np.pi * t])
    underline = np.array([at(0.0, 1.0), at(1.0, 0.9)], np.int32)
    pen = round(width / 165)
    cv2.polylines(ink, [wave, loop.astype(np.int32), underline], False, 0, pen, cv2.LINE_AA)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    light = 205 * (1 - 0.25 * (0.5 - 0.5 * np.cos(np.pi * (xx / width + yy / height) / 2)))
    paper = light[..., None] * np.array([1.0, 0.92, 0.78], np.float32)
    rgb = (0.12 + 0.88 * ink[..., None] / np.float32(255)) * paper
    rgb += np.random.default_rng(0).standard_normal(rgb.shape, dtype=np.float32) * 3
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def encode(rgb: np.ndarray, fmt: str) -> bytes:
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, fmt, quality=90 if fmt == "JPEG" else 80)
    return buffer.getvalue()


def post(url: str, body: bytes | None, headers: dict) -> tuple[int, dict]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


class Page:
    """One open page and its session."""

    def __init__(self, base: str):
        self.base = base
        reply = post(base + "/api/reset", None, {"X-Session": "new"})[1]
        # A server from before sessions existed answers without a token.
        self.headers = {"X-Session": reply["token"]} if "token" in reply else {}

    def photo(self, blob: bytes) -> tuple[int, float]:
        start = time.perf_counter()
        status, _ = post(self.base + "/api/reference/1", blob, self.headers)
        return status, time.perf_counter() - start


def summary(seconds: list[float]) -> dict:
    if not seconds:
        return {"n": 0}
    ordered = sorted(seconds)

    def at(q: float) -> float:
        return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]

    return {"n": len(ordered), "p50_s": at(0.5), "p95_s": at(0.95), "max_s": ordered[-1]}


def rss_mb(pid: int) -> float:
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=True
    )
    return int(out.stdout) / 1024


def start_server(package: str) -> tuple[subprocess.Popen, str, float]:
    """The package's server on 127.0.0.1, with the model loaded before it answers."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    code = (
        f"import sys, uvicorn; from {package} import server; server.verifier(); "
        "uvicorn.run(server.app, host='127.0.0.1', port=int(sys.argv[1]), log_level='warning')"
    )
    begin = time.perf_counter()
    process = subprocess.Popen([sys.executable, "-c", code, str(port)])
    base = f"http://127.0.0.1:{port}"
    while True:
        if process.poll() is not None:
            raise SystemExit(f"the {package} server exited before it answered; its error is above")
        try:
            urllib.request.urlopen(base + "/", timeout=1).read()
            return process, base, time.perf_counter() - begin
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.1)


def measure(base: str, pid: int | None) -> dict:
    twelve = phone_photo()
    photos = {
        "jpeg_12mp": encode(twelve, "JPEG"),
        "heic_12mp": encode(twelve, "HEIF"),
        "jpeg_48mp": encode(
            cv2.resize(twelve, (8064, 6048), interpolation=cv2.INTER_LINEAR), "JPEG"
        ),
    }
    result = {"photo_bytes": {k: len(v) for k, v in photos.items()}}
    page = Page(base)
    status, seconds = page.photo(photos["jpeg_12mp"])
    result["first_photo"] = {"status": status, "seconds": seconds}
    result["photo"] = {
        name: summary([page.photo(blob)[1] for _ in range(REPEATS)])
        for name, blob in photos.items()
    }
    if pid is not None:
        result["rss_mb_every_10_photos"] = []
        for i in range(SOAK_PHOTOS):
            page.photo(photos["jpeg_12mp"])
            if i % 10 == 9:
                result["rss_mb_every_10_photos"].append(round(rss_mb(pid), 1))
    result["pages_at_once"] = {}
    for count in PAGES:
        pages = [Page(base) for _ in range(count)]

        def run(p: Page) -> list[tuple[int, float]]:
            return [p.photo(photos["jpeg_12mp"]) for _ in range(PHOTOS_PER_PAGE)]

        begin = time.perf_counter()
        with ThreadPoolExecutor(count) as pool:
            replies = [r for batch in pool.map(run, pages) for r in batch]
        wall = time.perf_counter() - begin
        answered = [s for code, s in replies if code == 200]
        result["pages_at_once"][str(count)] = {
            "photos": len(replies),
            "turned_away_busy": sum(code == 503 for code, _ in replies),
            "other_errors": sum(code not in (200, 503) for code, _ in replies),
            "photos_per_s": len(answered) / wall,
            **summary(answered),
        }
    worker = threading.Thread(target=page.photo, args=(photos["jpeg_48mp"],))
    worker.start()
    time.sleep(0.3)
    begin = time.perf_counter()
    urllib.request.urlopen(base + "/", timeout=60).read()
    result["page_load_during_48mp_photo_s"] = time.perf_counter() - begin
    worker.join()
    if pid is not None:
        result["rss_mb_end"] = rss_mb(pid)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--url", help="a running server to measure instead of starting one")
    parser.add_argument(
        "--package", default="strokeprint", help="the package whose server to start"
    )
    args = parser.parse_args()
    folder = Path(importlib.import_module(args.package).__file__).parent
    revision = subprocess.run(
        ["git", "-C", str(folder), "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    report = {
        "package": args.package,
        "revision": revision,
        "machine": f"{platform.platform()} {platform.machine()}",
        "python": platform.python_version(),
    }
    if args.url:
        report |= measure(args.url.rstrip("/"), None)
    else:
        process, base, ready = start_server(args.package)
        try:
            report["seconds_to_ready"] = ready
            report["rss_mb_ready"] = rss_mb(process.pid)
            report |= measure(base, process.pid)
        finally:
            process.terminate()
            process.wait(timeout=60)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"bench_{args.name}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
