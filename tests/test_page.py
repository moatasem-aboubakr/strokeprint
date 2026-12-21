"""The page in Google Chrome at phone size, against the real server running in this process."""

import json
import socket
import threading
import time
import urllib.request

import cv2
import numpy as np
import pytest
import uvicorn
from playwright.sync_api import Error, expect, sync_playwright

from strokeprint import server

PHONE = {"width": 393, "height": 852}


@pytest.fixture(scope="module")
def base_url(app_model):
    # One synthetic drawing serves as all three references (see one_drawing_three_times).
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(app_model.settings, "copy_limit", 1.01)
        yield from serve()


def serve():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    instance = uvicorn.Server(
        uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    while not instance.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    instance.should_exit = True
    thread.join()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Error:
            pytest.skip("needs Google Chrome")
        yield browser
        browser.close()


@pytest.fixture(scope="module")
def signature(tmp_path_factory):
    page = np.full((900, 1600, 3), 235, np.uint8)
    font = cv2.FONT_HERSHEY_SCRIPT_COMPLEX
    cv2.putText(page, "Amberly", (160, 520), font, 6, (40, 30, 30), 9, cv2.LINE_AA)
    path = tmp_path_factory.mktemp("photos") / "signature.jpg"
    cv2.imwrite(str(path), page)
    return str(path)


def open_page(browser, base_url):
    """A fresh tab that has started its session, and the console errors it reports.

    Waits use locators: a string predicate polled in the page is JavaScript eval, which the
    page's Content-Security-Policy refuses.
    """
    page = browser.new_page(viewport=PHONE)
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    with page.expect_response("**/api/reset"):
        page.goto(base_url)
    expect(page.locator("#working")).to_have_text("")
    return page, errors


def choose_with_keyboard(page, path):
    with page.expect_file_chooser() as chooser:
        page.keyboard.press("Space")
    chooser.value.set_files(path)


def test_the_whole_check_works_from_the_keyboard(browser, base_url, signature):
    page, errors = open_page(browser, base_url)
    assert page.locator("#check").is_hidden()
    for n in (1, 2, 3):
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.closest('.slot').dataset.slot") == str(n)
        choose_with_keyboard(page, signature)
        page.wait_for_selector(f'.slot[data-slot="{n}"].good img')
    expect(page.locator("#agreement")).to_have_text("The references are good.")
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.closest('#check') !== null")
    choose_with_keyboard(page, signature)
    page.wait_for_selector("#result:not([hidden])")
    expect(page.locator("#verdict")).to_have_text("Same signature")
    assert page.evaluate("document.activeElement.id") == "verdict"
    page.locator("#reset").click()
    expect(page.locator("img[src]")).to_have_count(0)
    expect(page.locator("#verdict")).to_have_text("")
    assert errors == []


def test_an_error_on_the_server_is_not_reported_as_a_network_failure(
    browser, base_url, signature, monkeypatch
):
    page, errors = open_page(browser, base_url)

    def broken(rgb):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(server.verifier(), "photo", broken)
    page.locator('.slot[data-slot="1"] input').set_input_files(signature)
    expect(page.locator("#notice")).to_have_text(server.FAILED)
    expect(page.locator('.slot[data-slot="1"] .slot-note')).to_have_text("")
    # The server's 500 reply is the only error the browser reports.
    assert len(errors) == 1 and "500" in errors[0]


def test_two_tabs_are_independent_and_an_ended_session_says_so(browser, base_url, signature):
    first, _ = open_page(browser, base_url)
    second, _ = open_page(browser, base_url)
    first.locator('.slot[data-slot="1"] input').set_input_files(signature)
    first.wait_for_selector('.slot[data-slot="1"].good img')
    assert second.locator(".slot img").count() == 0
    # What a restart of the server, or a long idle time, does to every open page.
    server.state["sessions"].clear()
    second.locator('.slot[data-slot="1"] input').set_input_files(signature)
    expect(second.locator("#notice")).to_have_text(server.EXPIRED)
    assert second.locator(".slot img").count() == 0


def test_stalled_uploads_neither_block_others_nor_last(base_url, signature, monkeypatch):
    monkeypatch.setattr(server, "UPLOAD_SECONDS", 2)
    port = int(base_url.rsplit(":", 1)[1])
    token = json.loads(post(base_url + "/api/reset", b"", {"X-Session": "new"}))["token"]
    # More stalled uploads than photos the server queues: each promises a body it never sends.
    stalled = []
    for _ in range(server.MAX_WAITING + 1):
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(
            f"POST /api/reference/1 HTTP/1.1\r\nHost: x\r\nX-Session: {token}\r\n"
            "Content-Length: 100000\r\n\r\npartial".encode()
        )
        stalled.append(s)
    time.sleep(0.3)
    with open(signature, "rb") as f:
        reply = json.loads(post(base_url + "/api/reference/2", f.read(), {"X-Session": token}))
    assert reply["slot"] == 2 and "problem" not in reply
    # After the deadline each stalled upload is answered and its place freed.
    stalled[0].settimeout(10)
    assert stalled[0].recv(200).startswith(b"HTTP/1.1 408")
    for s in stalled:
        s.close()


def post(url, body, headers):
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def test_reset_discards_pending_and_queued_references(browser, base_url, signature):
    page, errors = open_page(browser, base_url)
    pending = []
    page.route("**/api/reference/*", lambda route: pending.append(route))
    with page.expect_request("**/api/reference/1"):
        page.locator('.slot[data-slot="1"] input').set_input_files(signature)
    page.locator('.slot[data-slot="2"] input').set_input_files(signature)
    with page.expect_response("**/api/reset"):
        page.locator("#reset").click()
        assert len(pending) == 1
        pending[0].continue_()
    expect(page.locator(".slot img")).to_have_count(0)
    assert len(pending) == 1
    assert errors == []
