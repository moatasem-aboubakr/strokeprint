"""Drive the page in Chrome at iPhone size: screenshots, keyboard order, accessibility tree,
axe-core WCAG scan, and the visible text of each state. Synthetic photos only.

Usage: python ui_audit.py BASE_URL PHOTOS_DIR AXE_JS OUT_DIR
"""

import json
import sys
import zlib
from pathlib import Path
from struct import pack

from playwright.sync_api import sync_playwright

BASE, PHOTOS, AXE, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"]


def png(width, height, value=0):
    raw = zlib.compress((b"\x00" + bytes([value]) * width) * height, 9)

    def chunk(kind, body):
        return pack(">I", len(body)) + kind + body + pack(">I", zlib.crc32(kind + body))

    header = pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def axe(page, label, report):
    page.add_script_tag(path=str(AXE))
    result = page.evaluate(
        "tags => axe.run(document, {runOnly: {type: 'tag', values: tags}})", TAGS
    )
    report["axe"][label] = [
        {
            "id": v["id"],
            "impact": v["impact"],
            "help": v["help"],
            "tags": [t for t in v["tags"] if t.startswith("wcag")],
            "nodes": [n["target"] for n in v["nodes"]],
        }
        for v in result["violations"]
    ]


def visible_text(page):
    return page.locator("body").inner_text()


def wait_idle(page):
    # Baseline page toggles the hidden attribute; the fixed page empties the text.
    page.wait_for_function(
        "(w => w.hidden || w.textContent === '')(document.getElementById('working'))"
    )
    page.wait_for_timeout(150)


def main():
    report = {"axe": {}, "states": {}}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        context = browser.new_context(
            viewport={"width": 393, "height": 852},
            device_scale_factor=3,
            is_mobile=True,
            has_touch=True,
            bypass_csp=True,
        )
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(BASE + "/")
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "01_empty.png"), full_page=True)
        report["states"]["empty"] = visible_text(page)
        report["aria_snapshot_empty"] = page.locator("body").aria_snapshot()
        axe(page, "empty", report)

        order = []
        for _ in range(8):
            page.keyboard.press("Tab")
            order.append(
                page.evaluate(
                    """() => { const e = document.activeElement;
                    return e === document.body ? 'body' :
                      `${e.tagName.toLowerCase()}${e.type ? '[' + e.type + ']' : ''} ` +
                      `"${(e.closest('label')?.innerText || e.innerText || '').trim().slice(0, 40)}"`; }"""
                )
            )
        report["tab_order"] = order

        slots = page.locator(".slot input")
        for i in range(3):
            slots.nth(i).set_input_files(str(PHOTOS / f"ref{i + 1}.jpg"))
            wait_idle(page)
        page.screenshot(path=str(OUT / "02_references.png"), full_page=True)
        report["states"]["references"] = visible_text(page)
        axe(page, "references", report)

        check = page.locator("#check input")
        for name in ("query_same_hand", "query_other_hand", "query_other_name"):
            check.set_input_files(str(PHOTOS / f"{name}.jpg"))
            wait_idle(page)
            page.wait_for_timeout(300)
            page.screenshot(path=str(OUT / f"03_{name}.png"), full_page=True)
            report["states"][name] = page.locator("#verdict").inner_text()
        axe(page, "verdict", report)

        slots.nth(0).set_input_files(str(PHOTOS / "blank.jpg"))
        wait_idle(page)
        page.screenshot(path=str(OUT / "04_reference_problem.png"), full_page=True)
        report["states"]["reference_problem"] = visible_text(page)

        extreme = OUT / "extreme_1x5000.png"
        extreme.write_bytes(png(1, 5000))
        slots.nth(1).set_input_files(str(extreme))
        wait_idle(page)
        page.screenshot(path=str(OUT / "05_unprocessable_photo.png"), full_page=True)
        report["states"]["unprocessable_photo"] = visible_text(page)
        extreme.unlink()

        page.locator("#reset").click()
        page.wait_for_timeout(400)
        report["states"]["after_start_over"] = visible_text(page)
        report["page_errors"] = errors
        browser.close()
    (OUT / "ui_audit.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "aria_snapshot_empty"}, indent=1))
    print(report["aria_snapshot_empty"])


if __name__ == "__main__":
    main()
