"""Screenshots of the page for the README, in Chrome, with synthetic signature photos only.

Usage: python screenshots.py BASE_URL PHOTOS_DIR OUT_DIR
"""

import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

BASE, PHOTOS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)


def enrol(page):
    with page.expect_response("**/api/reset"):
        page.goto(BASE)
    for n in (1, 2, 3):
        page.locator(f'.slot[data-slot="{n}"] input').set_input_files(str(PHOTOS / f"ref{n}.jpg"))
        page.wait_for_selector(f'.slot[data-slot="{n}"].filled')
    expect(page.locator("#agreement")).to_have_text("The references are good.")


def check(page, name):
    page.locator("#check input").set_input_files(str(PHOTOS / name))
    page.wait_for_selector("#result:not([hidden])")
    expect(page.locator("#working")).to_have_text("")
    page.wait_for_timeout(200)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    phone = browser.new_context(
        viewport={"width": 393, "height": 852},
        device_scale_factor=2,
        is_mobile=True,
        has_touch=True,
    )
    page = phone.new_page()
    with page.expect_response("**/api/reset"):
        page.goto(BASE)
    page.screenshot(path=str(OUT / "phone-start.png"))
    enrol(page)
    check(page, "query_same_hand.jpg")
    page.screenshot(path=str(OUT / "phone-same.png"), full_page=True)
    for name, label in (
        ("query_other_hand.jpg", "different"),
        ("query_other_name.jpg", "not-sure"),
    ):
        check(page, name)
        page.locator("section.card").nth(1).screenshot(path=str(OUT / f"phone-{label}.png"))
    page.locator('.slot[data-slot="2"] input').set_input_files(str(PHOTOS / "cut_off.jpg"))
    expect(page.locator("#agreement")).to_contain_text("border")
    page.locator("section.card").nth(0).screenshot(path=str(OUT / "phone-refused.png"))

    desktop = browser.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
    page = desktop.new_page()
    enrol(page)
    check(page, "query_same_hand.jpg")
    page.screenshot(path=str(OUT / "desktop-same.png"), full_page=True)
    browser.close()
print(sorted(p.name for p in OUT.iterdir()))
