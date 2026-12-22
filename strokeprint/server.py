"""Web server for the page. Photos are processed in memory and never written to disk.

Every visitor gets a session: Start over issues a random token that the page keeps in memory
and sends with each photo, and the session's three references live in this process's memory
until the session ends (Start over, idle timeout, or eviction when the server is full).
Nothing is stored. A request without a live token gets no reference data and changes nothing.
"""

import argparse
import base64
import hashlib
import logging
import re
import resource
import secrets
import socket
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import anyio
import cv2
import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image
from starlette.requests import ClientDisconnect

from strokeprint.preprocess import decode
from strokeprint.quality import MESSAGES
from strokeprint.verify import THRESHOLDS, Photo, Verifier

STATIC = Path(__file__).parent / "static"
PAGE = (STATIC / "index.html").read_text()
for asset in ("app.js", "styles.css"):
    PAGE = PAGE.replace("{{" + asset + "}}", (STATIC / asset).read_text())
VERDICTS = {
    "same": "Same signature",
    "different": "Different signature",
    "not_sure": "Not sure. Sign again and take a new photo.",
}
# A 48 MP iPhone photo is well under 32 MB as HEIC or JPEG; a larger body is not a phone photo
# and would otherwise be held in memory.
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
# Pillow refuses images above twice this many pixels: 100 MP covers phone cameras while one
# decode stays near 1 GB instead of the 2 GB Pillow's default allows.
Image.MAX_IMAGE_PIXELS = 50_000_000
# Phone photos are JPEG or HEIC and screenshots PNG. Anything else is refused before Pillow
# decodes it: some decoders are slow on crafted files, and EPS is written to a temporary file
# for Ghostscript. (iPhone JPEGs that hold a second image open as MPO through "JPEG".)
FORMATS = ["JPEG", "PNG", "HEIF"]
# A camera JPEG has one scan and a progressive one about ten; a JPEG of thousands of tiny scans
# can keep the decoder busy for a long time.
MAX_JPEG_SCANS = 64
# A session holds at most three cleaned images (about 0.3 MB); these bound the memory of all.
MAX_SESSIONS = 100
SESSION_SECONDS = 15 * 60
# When the server is full, only a session idle this long gives way to a new one, so filling
# the table cannot end the sessions of people who are using them.
EVICTION_GRACE_SECONDS = 2 * 60
# Uploads arriving at once, and the time one may take: a client that stops sending cannot hold a
# place for longer, and the page gives up after the same 60 seconds.
MAX_UPLOADS = 16
UPLOAD_SECONDS = 60
# Photos that have arrived are processed one at a time; beyond this many waiting, a photo is
# turned away rather than queued, which bounds both memory and the wait.
MAX_WAITING = 8
SESSION_HEADER = "X-Session"
EXPIRED = (
    "This session has ended: it was idle for 15 minutes, the server was full, or it restarted. "
    "Tap Start over."
)
BUSY = "Too many photos are being checked right now. Try again in a moment."
FULL = "The server is full. Try again in a few minutes."
SLOW = "The photo took too long to arrive. Check the connection and try again."
FAILED = "Something went wrong with that photo on the server. Take it again."
NOT_READY = "Add three matching references first."
TOO_LARGE = "{name} is too large. Take it again at a lower resolution."
UNREADABLE = "{name} is not a photo I can read. Take it again."

log = logging.getLogger("strokeprint")


def _sha256_source(pattern: str) -> str:
    block = re.search(pattern, PAGE, re.DOTALL).group(1)
    return "'sha256-" + base64.b64encode(hashlib.sha256(block.encode()).digest()).decode() + "'"


# The page may run only its own inline script and style, show crops sent as data: URLs, and
# talk to this server; no other site may frame it.
HEADERS = {
    "Content-Security-Policy": (
        f"default-src 'none'; script-src {_sha256_source(r'<script>(.*?)</script>')}; "
        f"style-src {_sha256_source(r'<style>(.*?)</style>')}; img-src data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


@dataclass
class Session:
    references: list = field(default_factory=lambda: [None, None, None])
    used: float = field(default_factory=time.monotonic)


class Expired(Exception):
    """The request carries no token of a live session."""


class Refused(Exception):
    """A request turned away (busy, full, too slow) with a message for the page."""

    def __init__(self, status: int, message: str):
        self.status, self.message = status, message


state: dict = {"verifier": None, "sessions": OrderedDict(), "uploading": 0, "waiting": 0}
# The model and the CPU are shared by every session, so photos are processed one at a time.
model_lock = threading.Lock()


def verifier() -> Verifier:
    if state["verifier"] is None:
        state["verifier"] = Verifier()
    return state["verifier"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading the model before serving makes a healthy server a ready one.
    verifier()
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(reap_sessions)
        try:
            yield
        finally:
            tasks.cancel_scope.cancel()
            state["sessions"].clear()


async def reap_sessions() -> None:
    while True:
        await anyio.sleep(min(1, SESSION_SECONDS))
        end_idle_sessions()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def headers_and_log(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # The page shows this message instead of a bare 500; the traceback goes to the log.
        log.exception("%s %s failed", request.method, request.url.path)
        response = JSONResponse({"ok": False, "message": FAILED}, status_code=500)
    response.headers.update(HEADERS)
    if request.url.path != "/healthz":
        # Method, path, status and time only: no address, no photo, no verdict.
        ms = (time.perf_counter() - start) * 1000
        log.info("%s %s %d %.0f ms", request.method, request.url.path, response.status_code, ms)
    return response


@app.exception_handler(Expired)
async def expired(request: Request, error: Expired) -> JSONResponse:
    return JSONResponse({"ok": False, "expired": True, "message": EXPIRED}, status_code=409)


@app.exception_handler(Refused)
async def refused(request: Request, error: Refused) -> JSONResponse:
    return JSONResponse({"ok": False, "message": error.message}, status_code=error.status)


@app.exception_handler(ClientDisconnect)
async def gone(request: Request, error: ClientDisconnect) -> Response:
    # The page went away mid-upload (closed, or the phone lost the network): no one to answer.
    return Response(status_code=400)


def end_idle_sessions() -> None:
    sessions, cutoff = state["sessions"], time.monotonic() - SESSION_SECONDS
    # Sessions are kept least recently used first.
    while sessions and next(iter(sessions.values())).used < cutoff:
        sessions.popitem(last=False)


def live_session(request: Request) -> Session:
    end_idle_sessions()
    token = request.headers.get(SESSION_HEADER, "")
    session = state["sessions"].get(token)
    if session is None:
        raise Expired
    session.used = time.monotonic()
    state["sessions"].move_to_end(token)
    return session


async def read_body(request: Request, keep: bool = True) -> bytes | None:
    """The photo, kept in memory, or None when it is larger than any phone photo.

    The photo arrives as the raw request body: multipart parsing would spool uploads larger
    than 1 MB (every phone photo) to a temporary file on disk. A refused request's body is
    read and dropped (keep=False), so the browser gets the reply, not a reset connection.
    """
    if int(request.headers.get("content-length", 0)) > MAX_UPLOAD_BYTES:
        return None
    if state["uploading"] >= MAX_UPLOADS:
        raise Refused(503, BUSY)
    state["uploading"] += 1
    chunks, size = [], 0
    try:
        with anyio.fail_after(UPLOAD_SECONDS):
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    return None
                if keep:
                    chunks.append(chunk)
    except TimeoutError:
        raise Refused(408, SLOW) from None
    finally:
        state["uploading"] -= 1
    return b"".join(chunks)


def read_photo(body: bytes | None, name: str) -> tuple[Photo | None, str | None]:
    """The processed photo and, when it cannot be used, the message to show.

    Runs in a worker thread under the lock, decoding included: one decoded photo at a time
    is what bounds the server's memory.
    """
    if body is None:
        return None, TOO_LARGE.format(name=name)
    with model_lock:
        try:
            # Opening reads only the header: the format and the size, not the pixels.
            with Image.open(BytesIO(body), formats=FORMATS) as image:
                scans = body.count(b"\xff\xda") if image.format in ("JPEG", "MPO") else 0
            if scans > MAX_JPEG_SCANS:
                return None, UNREADABLE.format(name=name)
            rgb = decode(body)
        except Image.DecompressionBombError:
            return None, TOO_LARGE.format(name=name)
        except Exception:  # noqa: BLE001
            # Decoders fail on damaged files in many ways (OSError, SyntaxError, struct.error);
            # each means the same to the person: the upload is not a readable photo.
            return None, UNREADABLE.format(name=name)
        photo = verifier().photo(rgb)
    return photo, MESSAGES[photo.problem].format(name=name) if photo.problem else None


async def receive_photo(request: Request, name: str) -> tuple[Photo | None, str | None]:
    """Receive the photo and process it in a worker thread, so the server keeps answering. It
    joins the queue only once it has arrived: a slow upload holds an upload place, not this."""
    body = await read_body(request)
    if state["waiting"] >= MAX_WAITING:
        raise Refused(503, BUSY)
    state["waiting"] += 1
    try:
        return await run_in_threadpool(read_photo, body, name)
    finally:
        state["waiting"] -= 1


def png_data_url(image) -> str:
    png = cv2.imencode(".png", image)[1]
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()


def crop_of(photo: Photo | None) -> str | None:
    return None if photo is None or photo.canonical is None else png_data_url(photo.canonical)


def reference_status(session: Session) -> dict:
    refs = session.references
    slots = [None if r is None else png_data_url(r.canonical) for r in refs]
    if any(r is None for r in refs):
        return {"slots": slots, "ready": False, "message": "", "retake": [], "kind": ""}
    found = verifier().agreement([r.embedding for r in refs])
    if found is None:
        message = "The references are good."
        return {"slots": slots, "ready": True, "message": message, "retake": [], "kind": ""}
    kind, retake = found
    n = retake[0] + 1
    message = {
        "copy": f"Reference {n} is the same signing as another reference. Sign again for it.",
        "outlier": f"Reference {n} does not match the other two. Sign it again.",
        "all": "The three references do not match each other. Sign three new ones.",
    }[kind]
    retake = [i + 1 for i in retake]
    return {"slots": slots, "ready": False, "message": message, "retake": retake, "kind": kind}


@app.get("/")
def page() -> HTMLResponse:
    return HTMLResponse(PAGE)


@app.get("/healthz")
def health() -> dict:
    # The lifespan loads the model before the server answers, so answering means ready.
    return {"ok": True}


# The session is looked up again after each await: Start over pressed while a photo was
# uploading or being processed ends that session, and the photo is then dropped. Between that
# lookup and the change to the references there is no await, so nothing can come in between.


@app.post("/api/reference/{slot}")
async def add_reference(slot: str, request: Request) -> JSONResponse:
    if slot not in ("1", "2", "3"):
        return JSONResponse({"error": "slot must be 1, 2 or 3"}, status_code=404)
    slot = int(slot)
    try:
        live_session(request)
    except Expired:
        await read_body(request, keep=False)
        raise
    photo, problem = await receive_photo(request, f"Reference {slot}")
    session = live_session(request)
    session.references[slot - 1] = None if problem else photo
    if problem:
        return JSONResponse(
            {"ok": False, "slot": slot, "problem": problem, "crop": crop_of(photo)}
            | reference_status(session)
        )
    return JSONResponse({"ok": True, "slot": slot} | reference_status(session))


@app.post("/api/check")
async def check(request: Request) -> JSONResponse:
    try:
        status = reference_status(live_session(request))
    except Expired:
        await read_body(request, keep=False)
        raise
    if not status["ready"]:
        await read_body(request, keep=False)
        return JSONResponse({"ok": False, "message": NOT_READY, "status": status})
    photo, problem = await receive_photo(request, "The photo")
    session = live_session(request)
    if problem:
        return JSONResponse({"ok": False, "problem": problem, "crop": crop_of(photo)})
    # The references can change while the photo is processed, through another tab.
    status = reference_status(session)
    if not status["ready"]:
        return JSONResponse({"ok": False, "message": NOT_READY, "status": status})
    references = session.references
    vectors = [r.embedding for r in references]
    if verifier().repeated(vectors, photo.embedding):
        return JSONResponse(
            {
                "ok": False,
                "problem": "This looks like a reference photo. Sign again and take a new photo.",
                "crop": crop_of(photo),
            }
        )
    verdict = verifier().verdict(vectors, photo.embedding)
    return JSONResponse(
        {
            "ok": True,
            "verdict": verdict,
            "message": VERDICTS[verdict],
            "crop": crop_of(photo),
            # The references this verdict used, so the page shows exactly what was compared.
            "references": [crop_of(r) for r in references],
        }
    )


@app.post("/api/reset")
async def reset(request: Request) -> JSONResponse:
    # A page on another site can send this header only after a CORS preflight, which this
    # server never grants, so other sites can neither open nor end sessions here.
    if SESSION_HEADER not in request.headers:
        return JSONResponse({"ok": False, "message": "Start over from the page."}, status_code=403)
    sessions = state["sessions"]
    sessions.pop(request.headers[SESSION_HEADER], None)
    end_idle_sessions()
    if len(sessions) >= MAX_SESSIONS:
        if next(iter(sessions.values())).used > time.monotonic() - EVICTION_GRACE_SECONDS:
            raise Refused(503, FULL)
        # The least recently used page is told to start over the next time it is used.
        sessions.popitem(last=False)
    token = secrets.token_urlsafe(16)
    sessions[token] = Session()
    return JSONResponse({"ok": True, "token": token})


def lan_address() -> str | None:
    """This computer's address on the local network, or None when it has no network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            # Connecting a UDP socket sends nothing; it only selects the outgoing interface.
            s.connect(("192.0.2.1", 80))
        except OSError:
            return None
        return s.getsockname()[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    # By default every interface, so a phone on the same network can connect; 127.0.0.1 keeps it
    # to this computer, and a container names the address it is reached through.
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not THRESHOLDS.exists():
        raise SystemExit(f"No model: {THRESHOLDS} is missing. See README.md.")
    # Each connection holds a file descriptor, and one that never finishes sending its request
    # is never closed. macOS allows 256 by default, which a few hundred such connections use up.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 10240)), hard))
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    host = args.host or "0.0.0.0"
    try:
        listener.bind((host, args.port))
    except OSError as error:
        raise SystemExit(f"Cannot listen on {host}:{args.port} ({error.strerror}).") from None
    if args.host:
        log.info("Listening on %s:%d.", args.host, args.port)
    elif address := lan_address():
        log.info("Open http://%s:%d (a phone must be on the same network).", address, args.port)
    else:
        log.info("No network found. Open http://localhost:%d on this computer.", args.port)
    # Shutdown waits at most this long for uploads still in progress.
    config = uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=10)
    uvicorn.Server(config).run(sockets=[listener])


if __name__ == "__main__":
    main()
