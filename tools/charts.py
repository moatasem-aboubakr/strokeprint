"""Static SVG charts for the report, from results/benchmarks/bench_*.json. Every chart has a table beside it
in the report (orange is below 3:1 on white, so values are also printed on the marks).

Usage: python charts.py BEFORE_JSONS AFTER_JSONS OUT_DIR
BEFORE_JSONS and AFTER_JSONS are comma-separated runs of each version; charts show their mean.
"""

import json
import sys
from pathlib import Path

RUNS = [[json.loads(Path(f).read_text()) for f in arg.split(",")] for arg in sys.argv[1:3]]
OUT = Path(sys.argv[3])


def mean(runs, get):
    values = [get(r) for r in runs]
    if isinstance(values[0], list):
        return [sum(v) / len(v) for v in zip(*values, strict=True)]
    return sum(values) / len(values)


def nice(top):
    """A round axis maximum above top: 1, 2 or 5 times a power of ten, in quarters."""
    step = 10 ** len(str(int(top / 4))) / 10 if top >= 4 else 0.25
    for k in (1, 2, 2.5, 5, 10):
        if 4 * k * step >= top:
            return 4 * k * step
    return top


OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"Before": "#257de0", "After": "#f47230"}
FONT = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"


def svg_open(width, height):
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}'><rect width='100%' height='100%' fill='#ffffff'/>"
    )


def text(x, y, s, size=12, color=INK, anchor="start", weight="400"):
    return (
        f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{color}' "
        f"text-anchor='{anchor}' font-weight='{weight}'>{s}</text>"
    )


def bar(x, y, w, h, color):
    """A vertical bar with a 4px rounded top (the data end) and a square base."""
    r = min(4, w / 2, h)
    return (
        f"<path d='M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
        f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z' "
        f"fill='{color}'/>"
    )


def legend(x, y, names):
    out = []
    for name in names:
        out.append(
            f"<rect x='{x}' y='{y - 9}' width='10' height='10' rx='2' fill='{SERIES[name]}'/>"
        )
        out.append(text(x + 15, y, name, 12, MUTED))
        x += 15 + 9 * len(name) + 18
    return "".join(out)


def grouped_bars(title, subtitle, groups, values, unit, path, ymax=None):
    width, height, left, right, top, bottom = 640, 320, 56, 16, 64, 44
    plot_w, plot_h = width - left - right, height - top - bottom
    ymax = ymax or nice(max(v for pair in values for v in pair) * 1.1)
    parts = [
        svg_open(width, height),
        text(left, 22, title, 15, INK, weight="600"),
        text(left, 41, subtitle, 12, MUTED),
        legend(width - right - 150, 22, list(SERIES)),
    ]
    for i in range(5):
        v = ymax * i / 4
        y = top + plot_h - plot_h * i / 4
        parts.append(
            f"<line x1='{left}' x2='{width - right}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}' stroke-width='1'/>"
        )
        parts.append(text(left - 8, y + 4, f"{v:.1f}", 11, MUTED, "end"))
    parts.append(
        text(14, top + plot_h / 2, unit, 11, MUTED, "middle").replace(
            "<text", f"<text transform='rotate(-90 14 {top + plot_h / 2:.1f})'", 1
        )
    )
    band = plot_w / len(groups)
    bw = min(24, band / 4)
    for g, (name, pair) in enumerate(zip(groups, values, strict=True)):
        cx = left + band * (g + 0.5)
        for k, (series, v) in enumerate(zip(SERIES, pair, strict=True)):
            x = cx - bw - 1 + k * (bw + 2)
            h = plot_h * v / ymax
            parts.append(bar(x, top + plot_h - h, bw, h, SERIES[series]))
            parts.append(text(x + bw / 2, top + plot_h - h - 5, f"{v:.2f}", 11, INK, "middle"))
        parts.append(text(cx, height - bottom + 18, name, 12, MUTED, "middle"))
    parts.append("</svg>")
    path.write_text("".join(parts))


def lines(title, subtitle, xs, series, unit, path, xlabel):
    width, height, left, right, top, bottom = 640, 320, 56, 70, 64, 48
    plot_w, plot_h = width - left - right, height - top - bottom
    ymax = nice(max(v for vals in series.values() for v in vals) * 1.1)
    xmin, xmax = min(xs), max(xs)
    parts = [
        svg_open(width, height),
        text(left, 22, title, 15, INK, weight="600"),
        text(left, 41, subtitle, 12, MUTED),
        legend(width - right - 80, 22, list(series)),
    ]
    for i in range(5):
        v = ymax * i / 4
        y = top + plot_h - plot_h * i / 4
        parts.append(
            f"<line x1='{left}' x2='{width - right}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}' stroke-width='1'/>"
        )
        parts.append(text(left - 8, y + 4, f"{v:.0f}", 11, MUTED, "end"))
    for x in xs:
        px = left + plot_w * (x - xmin) / (xmax - xmin)
        parts.append(text(px, height - bottom + 18, str(x), 11, MUTED, "middle"))
    parts.append(text(left + plot_w / 2, height - 8, xlabel, 11, MUTED, "middle"))
    parts.append(
        text(14, top + plot_h / 2, unit, 11, MUTED, "middle").replace(
            "<text", f"<text transform='rotate(-90 14 {top + plot_h / 2:.1f})'", 1
        )
    )
    for name, vals in series.items():
        pts = [
            (left + plot_w * (x - xmin) / (xmax - xmin), top + plot_h - plot_h * v / ymax)
            for x, v in zip(xs, vals, strict=True)
        ]
        d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
        parts.append(
            f"<path d='{d}' fill='none' stroke='{SERIES[name]}' stroke-width='2' stroke-linejoin='round' stroke-linecap='round'/>"
        )
        ex, ey = pts[-1]
        parts.append(
            f"<circle cx='{ex:.1f}' cy='{ey:.1f}' r='4' fill='{SERIES[name]}' stroke='#ffffff' stroke-width='2'/>"
        )
        parts.append(text(ex + 8, ey + 4, f"{vals[-1]:.0f}", 11, INK))
    parts.append("</svg>")
    path.write_text("".join(parts))


names = {"jpeg_12mp": "12 MP JPEG", "heic_12mp": "12 MP HEIC", "jpeg_48mp": "48 MP JPEG"}
before, after = RUNS
grouped_bars(
    "Time to answer one photo",
    f"Median of 7, mean of {len(before)} runs per version, same Mac and photos",
    [names[k] for k in names] + ["First photo"],
    [
        (
            mean(before, lambda r, k=k: r["photo"][k]["p50_s"]),
            mean(after, lambda r, k=k: r["photo"][k]["p50_s"]),
        )
        for k in names
    ]
    + [
        (
            mean(before, lambda r: r["first_photo"]["seconds"]),
            mean(after, lambda r: r["first_photo"]["seconds"]),
        )
    ],
    "seconds",
    OUT / "latency.svg",
)
series = {
    "Before": mean(before, lambda r: r["rss_mb_every_10_photos"]),
    "After": mean(after, lambda r: r["rss_mb_every_10_photos"]),
}
xs = list(range(10, 10 * len(series["Before"]) + 1, 10))
lines(
    "Server memory over 150 photos",
    f"Resident memory after every 10th 12 MP photo, mean of {len(before)} runs",
    xs,
    series,
    "MB",
    OUT / "memory.svg",
    "photos processed",
)
pages = list(before[0]["pages_at_once"])
grouped_bars(
    "Throughput with several pages at once",
    f"Photos answered per second, 12 MP JPEG, mean of {len(before)} runs",
    [f"{p} page{'s' if p != '1' else ''}" for p in pages],
    [
        (
            mean(before, lambda r, p=p: r["pages_at_once"][p]["photos_per_s"]),
            mean(after, lambda r, p=p: r["pages_at_once"][p]["photos_per_s"]),
        )
        for p in pages
    ],
    "photos per second",
    OUT / "throughput.svg",
)
print(sorted(p.name for p in OUT.iterdir()))
