"""The HTTP layer: sessions, upload limits, error replies and headers, with synthetic photos."""

import base64
import hashlib
import re
import socket
from io import BytesIO

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from strokeprint import server


def photo(text: str = "Amberly", shift: int = 0) -> bytes:
    """A JPEG of a handwriting-like name on white paper; shifted copies of it agree."""
    page = np.full((900, 1600, 3), 235, np.uint8)
    font = cv2.FONT_HERSHEY_SCRIPT_COMPLEX
    cv2.putText(page, text, (150 + shift, 520), font, 6, (40, 30, 30), 9, cv2.LINE_AA)
    return cv2.imencode(".jpg", page)[1].tobytes()


def start_over(client: TestClient) -> None:
    reply = client.post("/api/reset", headers={"X-Session": client.headers.get("X-Session", "")})
    client.headers["X-Session"] = reply.json()["token"]


def enrolled_client() -> TestClient:
    client = TestClient(server.app)
    start_over(client)
    for slot in (1, 2, 3):
        reply = client.post(f"/api/reference/{slot}", content=photo(shift=10 * slot)).json()
    assert reply["ready"], reply
    return client


@pytest.fixture
def client(one_drawing_three_times):
    return enrolled_client()


def test_another_device_or_an_old_page_can_neither_read_nor_change_the_references(client):
    session = server.state["sessions"][client.headers["X-Session"]]
    enrolled = list(session.references)
    other = TestClient(server.app)
    for headers in ({}, {"X-Session": "guess"}, {"X-Session": "none"}):
        reply = other.post("/api/reference/3", content=b"not a photo", headers=headers)
        assert reply.status_code == 409
        assert reply.json() == {"ok": False, "expired": True, "message": server.EXPIRED}
        reply = other.post("/api/check", content=photo(), headers=headers)
        assert reply.status_code == 409 and "verdict" not in reply.json()
    assert session.references == enrolled
    assert client.post("/api/check", content=photo()).json()["verdict"] == "same"
    # A restarted server holds no sessions until a page starts over.
    server.state["sessions"].clear()
    assert client.post("/api/check", content=photo()).json()["message"] == server.EXPIRED


def test_sessions_are_independent(client):
    other = TestClient(server.app)
    start_over(other)
    assert other.post("/api/check", content=photo()).json()["message"] == server.NOT_READY
    reply = other.post("/api/reference/1", content=photo("Quist")).json()
    assert reply["slots"][1:] == [None, None]
    assert client.post("/api/check", content=photo()).json()["verdict"] == "same"


def test_start_over_ends_the_old_session(client):
    old = client.headers["X-Session"]
    start_over(client)
    assert old not in server.state["sessions"]
    other = TestClient(server.app, headers={"X-Session": old})
    assert other.post("/api/check", content=photo()).status_code == 409
    assert client.post("/api/check", content=photo()).json()["message"] == server.NOT_READY


def test_idle_sessions_end(client, monkeypatch):
    monkeypatch.setattr(server, "SESSION_SECONDS", -1)
    assert client.post("/api/check", content=photo()).status_code == 409


def test_a_full_server_ends_only_a_session_left_idle(one_drawing_three_times, monkeypatch):
    server.state["sessions"].clear()
    first, second, newcomer = (TestClient(server.app) for _ in range(3))
    start_over(first)
    start_over(second)
    # Using a session makes it the most recently used, so the second is now the oldest.
    first.post("/api/check", content=photo())
    monkeypatch.setattr(server, "MAX_SESSIONS", 2)
    # Both were used within the grace period: a newcomer is turned away, nobody's work ends.
    reply = newcomer.post("/api/reset", headers={"X-Session": "new"})
    assert reply.status_code == 503 and reply.json()["message"] == server.FULL
    assert len(server.state["sessions"]) == 2
    monkeypatch.setattr(server, "EVICTION_GRACE_SECONDS", -1)
    start_over(newcomer)
    live = set(server.state["sessions"])
    assert live == {first.headers["X-Session"], newcomer.headers["X-Session"]}
    assert second.post("/api/check", content=photo()).status_code == 409


def test_a_busy_server_turns_photos_away(client, monkeypatch):
    for limit in ("MAX_WAITING", "MAX_UPLOADS"):
        with monkeypatch.context() as patch:
            patch.setattr(server, limit, 0)
            reply = client.post("/api/reference/1", content=photo())
            assert reply.status_code == 503 and reply.json()["message"] == server.BUSY
    assert server.state["sessions"][client.headers["X-Session"]].references[0] is not None


def test_a_page_on_another_site_cannot_open_or_end_a_session(client):
    # A form or a no-cors fetch from another site cannot attach the custom header.
    other = TestClient(server.app)
    reply = other.post("/api/reset", headers={"Origin": "http://elsewhere.test"})
    assert reply.status_code == 403
    assert client.post("/api/check", content=photo()).json()["verdict"] == "same"


def test_start_over_while_a_photo_is_uploading_discards_that_photo(client):
    token = client.headers["X-Session"]
    body = photo()

    def arriving():
        yield body[: len(body) // 2]
        # What Start over does to the old session, pressed while the photo arrives.
        del server.state["sessions"][token]
        yield body[len(body) // 2 :]

    reply = client.post("/api/reference/1", content=arriving())
    assert reply.status_code == 409
    assert token not in server.state["sessions"]


def test_a_body_larger_than_any_phone_photo_is_refused(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 1000)

    def without_length():
        for _ in range(20):
            yield bytes(100)

    reply = client.post("/api/check", content=without_length()).json()
    assert reply["problem"] == "The photo is too large. Take it again at a lower resolution."
    reply = client.post("/api/reference/1", content=bytes(1001)).json()
    assert reply["problem"] == "Reference 1 is too large. Take it again at a lower resolution."


def test_an_image_with_too_many_pixels_is_refused_before_decoding(client):
    huge = cv2.imencode(".png", np.full((12000, 9000), 255, np.uint8))[1].tobytes()
    reply = client.post("/api/reference/1", content=huge).json()
    assert reply["problem"] == "Reference 1 is too large. Take it again at a lower resolution."


def test_an_image_thousands_of_times_taller_than_wide_gets_an_answer(client):
    # It crashed preprocessing before the release hardening (docs/experiments.md).
    tall = cv2.imencode(".png", np.zeros((5000, 1), np.uint8))[1].tobytes()
    reply = client.post("/api/reference/1", content=tall).json()
    assert (
        reply["problem"]
        == "Reference 1 shows no signature. Photograph the signature on blank paper."
    )


def image_bytes(fmt: str, **options) -> bytes:
    buffer = BytesIO()
    Image.fromarray(cv2.imdecode(np.frombuffer(photo(), np.uint8), cv2.IMREAD_COLOR)).save(
        buffer, fmt, **options
    )
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("fmt", "options", "readable"),
    [
        ("JPEG", {}, True),
        ("JPEG", {"progressive": True}, True),
        ("PNG", {}, True),
        ("HEIF", {}, True),
        ("TIFF", {}, False),
        ("GIF", {}, False),
        ("EPS", {}, False),
    ],
)
def test_only_jpeg_png_and_heic_are_read(client, fmt, options, readable):
    reply = client.post("/api/reference/1", content=image_bytes(fmt, **options)).json()
    unreadable = "Reference 1 is not a photo I can read. Take it again."
    assert (reply.get("problem") != unreadable) == readable, reply.get("problem")


def test_a_jpeg_of_too_many_scans_is_refused_before_decoding(client):
    jpeg = image_bytes("JPEG")
    # An application segment holding scan markers counts like scans, which is enough to test
    # the count; a real file of thousands of tiny scans keeps the decoder busy for a long time.
    payload = b"\xff\xda" * server.MAX_JPEG_SCANS
    segment = b"\xff\xef" + (len(payload) + 2).to_bytes(2, "big") + payload
    reply = client.post("/api/reference/1", content=jpeg[:2] + segment + jpeg[2:]).json()
    assert reply["problem"] == "Reference 1 is not a photo I can read. Take it again."


def test_a_refused_retake_clears_its_slot(client):
    blank = cv2.imencode(".jpg", np.full((900, 1600, 3), 235, np.uint8))[1].tobytes()
    reply = client.post("/api/reference/2", content=blank).json()
    assert not reply["ok"] and "shows no signature" in reply["problem"]
    assert reply["slots"][1] is None and not reply["ready"]
    assert client.post("/api/check", content=photo()).json()["message"] == server.NOT_READY


def test_the_verdict_comes_with_the_references_it_used(client):
    slots = client.post("/api/reference/3", content=photo(shift=30)).json()["slots"]
    reply = client.post("/api/check", content=photo()).json()
    assert reply["references"] == slots


def test_the_same_photo_twice_is_named_as_one_signing(app_model):
    client = TestClient(server.app)
    start_over(client)
    for slot in (1, 2, 3):
        reply = client.post(f"/api/reference/{slot}", content=photo()).json()
    assert not reply["ready"]
    assert (
        reply["message"]
        == "Reference 2 is the same signing as another reference. Sign again for it."
    )
    assert reply["retake"] == [2] and reply["kind"] == "copy"


def test_a_sheet_photographed_on_a_desk_is_refused(app_model):
    desk = np.full((1500, 2000, 3), (40, 55, 70), np.uint8)
    desk[200:1300, 350:1650] = (200, 210, 215)
    font = cv2.FONT_HERSHEY_SCRIPT_COMPLEX
    cv2.putText(desk, "Amberly", (600, 800), font, 4, (60, 30, 30), 8, cv2.LINE_AA)
    client = TestClient(server.app)
    start_over(client)
    reply = client.post("/api/reference/1", content=cv2.imencode(".jpg", desk)[1].tobytes()).json()
    assert reply["problem"] == (
        "Reference 1 shows the edge of the paper. Move closer so that only paper shows "
        "around the signature."
    )


def test_an_error_while_processing_a_photo_comes_back_as_a_message(app_model, monkeypatch):
    client = TestClient(server.app, raise_server_exceptions=False)
    start_over(client)

    def broken(rgb):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(app_model, "photo", broken)
    reply = client.post("/api/reference/2", content=photo())
    assert reply.status_code == 500
    assert reply.json() == {"ok": False, "message": server.FAILED}
    assert not server.model_lock.locked()


def test_the_page_may_run_only_its_own_script_and_style():
    reply = TestClient(server.app).get("/")
    policy = reply.headers["content-security-policy"]
    for tag in ("script", "style"):
        block = re.search(f"<{tag}>(.*?)</{tag}>", reply.text, re.DOTALL).group(1)
        digest = base64.b64encode(hashlib.sha256(block.encode()).digest()).decode()
        assert f"{tag}-src 'sha256-{digest}';" in policy
    assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
    assert reply.headers["x-content-type-options"] == "nosniff"


def test_health_and_no_api_documentation():
    client = TestClient(server.app)
    assert client.get("/healthz").json() == {"ok": True}
    assert [client.get(p).status_code for p in ("/docs", "/redoc", "/openapi.json")] == [404] * 3
    assert client.post("/api/reference/x", content=b"").status_code == 404


def test_no_network_gives_no_lan_address(monkeypatch):
    def unreachable(self, address):
        raise OSError(51, "Network is unreachable")

    monkeypatch.setattr(socket.socket, "connect", unreachable)
    assert server.lan_address() is None


def test_idle_references_are_released_without_new_traffic(app_model, monkeypatch):
    import time

    monkeypatch.setattr(server, "SESSION_SECONDS", 0.05)
    with TestClient(server.app) as client:
        start_over(client)
        token = client.headers["X-Session"]
        deadline = time.monotonic() + 2
        while token in server.state["sessions"] and time.monotonic() < deadline:
            time.sleep(0.02)
        assert token not in server.state["sessions"]
