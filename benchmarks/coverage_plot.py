"""Draw the README comparison from ScanNet++ geometry measurements, with no plotting dependencies."""

import argparse
import csv
from html import escape
from pathlib import Path
from statistics import mean

from report import SCAN_NAMES

INK = "#172d36"
GRAY = "#5d6b6d"
RUST = "#b93e22"
PAPER = "#f8f8f4"
KINDS = ("tracks", "matched", "fused")


def rows(path):
    scenes = {}
    with path.open() as stream:
        for record in csv.DictReader(stream):
            values = scenes.setdefault(record["scene"], {})
            key = record["output"]
            if key in values or key not in KINDS:
                raise ValueError("Expected one measurement per scene and point set")
            values[key] = 100 * float(record["f1_5cm"])
    if not scenes or any(set(values) != set(KINDS) for values in scenes.values()):
        raise ValueError("Incomplete point coverage data")
    result = [
        (name, [values[k] for k in KINDS]) for name, values in sorted(scenes.items())
    ]
    result.append(("Mean", [mean(s) for s in zip(*(v for _, v in result))]))
    return result


def svg(data):
    h = 106 + 46 * len(data)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {h}" width="1080" height="{h}" role="img">',
        "<title>ScanNet++ point coverage at 5 cm</title>",
        "<desc>F1 scores for observed tracks, fused samples at the same count, and complete clouds. Larger is better.</desc>",
        f'<rect width="1080" height="{h}" fill="{PAPER}"/>',
        f'<rect y="{h - 63}" width="1080" height="63" fill="#eeeee8"/>',
        '<g font-family="Arial,Helvetica,sans-serif" font-size="19" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, s, anchor="start", color=INK, weight=400, size=19):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}" font-size="{size}">{escape(str(s))}</text>'
        )

    def x(v):
        return round(202 + (v - 35) * 10, 2)

    def dot(x, y, j):
        fill = (INK, PAPER, RUST)[j]
        edge = (INK, RUST, RUST)[j]
        out.append(
            f'<circle cx="{x}" cy="{y}" r="5.6" fill="{fill}" stroke="{edge}" stroke-width="2.4"/>'
        )

    text(28, 38, "ScanNet++", weight=700, size=21)
    text(28, 64, "F1 at 5 cm (%)", color=GRAY, size=17)
    for tick in range(40, 81, 10):
        p = x(tick)
        text(p, 58, f"{tick}%", "middle", GRAY, size=16)
        out.append(f'<path d="M{p} 73V{h - 18}" stroke="#d7dbd6"/>')
    for i, (col, label) in enumerate(
        [(764, "Tracks"), (893, "Matched"), (1017, "Full")]
    ):
        dot(col - (40, 52, 26)[i], 33, i)
        text(col + 9, 40, label, "middle", RUST if i == 2 else INK, 600, 18)
    text(893, 64, "Same count", "middle", GRAY, size=15)
    for i, (name, values) in enumerate(data):
        last = i == len(data) - 1
        y = 98 + i * 46 + last * 8
        weight = 700 if last else 400
        text(28, y + 7, SCAN_NAMES.get(name, name), weight=weight)
        out.append(
            f'<path d="M{x(min(values))} {y}H{x(max(values))}" stroke="#c3b6a8" stroke-width="3"/>'
        )
        for j, (col, value) in enumerate(zip([798, 930, 1048], values)):
            dot(x(value), y, j)
            text(col, y + 7, f"{value:.2f}", "end", RUST if j == 2 else INK, weight)
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(svg(rows(args.geometry)))
