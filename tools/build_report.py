# /// script
# dependencies = ["Markdown>=3.7", "playwright>=1.65.3"]
# ///
"""Render the Markdown report to a print-styled HTML file and a PDF (Chrome via Playwright).

Usage: uv run tools/build_report.py REPORT_MD OUT_PDF
Images are resolved relative to the Markdown file.
"""

import re
import sys
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

SOURCE, PDF = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 10pt/1.5 -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; color: #191919; margin: 0; }
h1 { font-size: 22pt; line-height: 1.2; margin: 0 0 4mm; letter-spacing: -0.01em; }
h2 { font-size: 14.5pt; margin: 9mm 0 3mm; padding-top: 2mm; border-top: 1px solid #d9d9d9; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 6mm 0 2mm; break-after: avoid; }
h4 { font-size: 10.5pt; margin: 4mm 0 1.5mm; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
a { color: #0b57d0; text-decoration: none; }
code { font: 8.8pt/1.4 "SF Mono", Menlo, Consolas, monospace; background: #f3f4f6; padding: 0 3px; border-radius: 3px; }
pre { background: #f3f4f6; padding: 3mm; border-radius: 4px; overflow-wrap: anywhere; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 3mm 0 4mm; font-size: 8.8pt; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border-bottom: 1px solid #e3e3e3; padding: 1.6mm 2mm; text-align: left; vertical-align: top; }
th { background: #f5f6f8; font-weight: 600; border-bottom: 1px solid #cfcfcf; }
img { max-width: 100%; break-inside: avoid; }
.cover { padding: 30mm 0 10mm; break-after: page; }
.cover .meta { color: #666; font-size: 10.5pt; margin-top: 6mm; }
.cover .verdict { margin-top: 14mm; padding: 5mm 6mm; border-left: 4px solid #8a5300; background: #fcf1df; font-size: 11pt; }
figure { margin: 4mm 0; break-inside: avoid; }
figcaption { color: #666; font-size: 8.8pt; margin-top: 1mm; }
.shots { display: flex; gap: 4mm; align-items: flex-start; break-inside: avoid; }
.shots img { border: 1px solid #ddd; border-radius: 3mm; }
blockquote { margin: 3mm 0; padding: 2mm 4mm; border-left: 3px solid #d0d5dd; color: #333; background: #fafafa; }
"""


def main() -> None:
    text = SOURCE.read_text()
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "sane_lists", "attr_list", "md_in_html", "toc"]
    )
    # Raw HTML blocks in the Markdown (cover page, screenshot rows) pass through unchanged.
    title = re.search(r"^# (.+)$", text, re.MULTILINE).group(1)
    html = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{title}</title>"
        f"<base href='{SOURCE.parent.as_uri()}/'><style>{CSS}</style></head><body>{body}</body></html>"
    )
    out_html = PDF.with_suffix(".html")
    out_html.write_text(html)
    footer = (
        "<div style='width:100%;font:8pt -apple-system,Helvetica,Arial;color:#888;"
        "padding:0 16mm;display:flex;justify-content:space-between'>"
        f"<span>{title}</span><span><span class='pageNumber'></span> / <span class='totalPages'></span></span></div>"
    )
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(out_html.as_uri())
        page.wait_for_load_state("networkidle")
        page.pdf(
            path=str(PDF),
            format="A4",
            print_background=True,
            display_header_footer=True,
            header_template="<span></span>",
            footer_template=footer,
            margin={"top": "18mm", "bottom": "20mm", "left": "16mm", "right": "16mm"},
        )
        page.emulate_media(media="print")
        page.set_viewport_size({"width": 794, "height": 1123})
        page.screenshot(path=str(PDF.with_name("report_preview.png")), full_page=True)
        browser.close()
    pages = PDF.read_bytes().count(b"/Type /Page") - PDF.read_bytes().count(b"/Type /Pages")
    print(f"{PDF} written, {pages} pages, {PDF.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
