"""Read the 45 fault markers of the report's unencoded fault figure and map each one to
the operation just before it.

    python analysis/steane_faults/part2_paired/extract_markers.py

Source: Overleaf/figures/ct-unencoded-fault-circuit-only.pdf (report figure
"Corresponding fault locations in the unencoded circuit"). Each marker is a red square
split into an X half (top) and a Z half (bottom).

For every marker the script finds, on the same wire, the nearest gate glyph to its left
(box label H, P with its angle, X, Z, T†, M; CNOT control dot; CNOT target circle) or
"input" if there is none. The markers on each wire, read left to right, are then matched
one to one with the operations on that wire in circuit_model.py (input or |0> preparation
first, then PRE and the feedforward blocks t1, t2, s1, s2 in order). The match is accepted
only if the glyph type and the phase angle of every marker agree with the model operation.

Writes results/marker_mapping.csv and figures/markers_annotated.png (marker ids drawn on
the figure).
"""
import csv
import sys
from math import pi
from pathlib import Path

import numpy as np
import pdfplumber

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import circuit_model as cm  # noqa: E402

FIGURE = ROOT / "Overleaf" / "figures" / "ct-unencoded-fault-circuit-only.pdf"
RED = (0.7254902, 0.1254902, 0.22352942)
WIRES = ("q1", "a1", "q2", "a2", "b1", "b2")


def _angle(text):
    t = text.replace("\xad", "-").replace("−", "-")
    sign = -1 if t.startswith("-") else 1
    den = int(t.split("/")[1])
    return sign * pi / den


def read_figure(path=FIGURE):
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        words = page.extract_words(extra_attrs=["size"])
        wire_y = {w["text"]: (w["top"] + w["bottom"]) / 2 for w in words if w["text"] in WIRES and w["size"] > 11}
        near = lambda y: min(wire_y, key=lambda k: abs(wire_y[k] - y))
        halves = [o for o in page.curves if tuple(round(v, 6) for v in (o.get("non_stroking_color") or ())) ==
                  tuple(round(v, 6) for v in RED)]
        by_x = {}
        for o in halves:
            by_x.setdefault(round((o["x0"] + o["x1"]) / 2, 2), []).append(o)
        markers = []
        for x, hs in by_x.items():
            hs.sort(key=lambda o: o["top"])
            for k in range(0, len(hs) - 1):
                if abs(hs[k]["bottom"] - hs[k + 1]["top"]) < 1.0:
                    y = hs[k]["bottom"]
                    markers.append({"x": x, "y": y, "wire": near(y)})
        glyphs = []
        angles = [(w, _angle(w["text"])) for w in words if abs(w["size"] - 6.3) < 0.2]
        for w in words:
            if abs(w["size"] - 9.0) < 0.2:
                cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
                g = {"x": cx, "wire": near(cy), "type": w["text"]}
                if w["text"] == "P":
                    a = min(angles, key=lambda t: abs((t[0]["x0"] + t[0]["x1"]) / 2 - cx) + abs(t[0]["top"] - w["bottom"]))
                    g["type"] = f"P({a[1] / pi:+.3f}pi)"
                glyphs.append(g)
        for o in page.curves:
            wdt = o["x1"] - o["x0"]
            cx, cy = (o["x0"] + o["x1"]) / 2, (o["top"] + o["bottom"]) / 2
            if abs(wdt - 5.76) < 0.05:
                glyphs.append({"x": cx, "wire": near(cy), "type": "CNOT control"})
            elif abs(wdt - 10.24) < 0.05:
                glyphs.append({"x": cx, "wire": near(cy), "type": "CNOT target"})
        size = (page.width, page.height)
    return markers, glyphs, size


def model_sequence(wire):
    """Operations on one wire in circuit order: (descriptor, Location or None, label)."""
    locs = cm.unencoded_locations()
    seq = []
    if wire.startswith("q"):
        seq.append(("input", None, "input"))
    for l in locs:
        if l.wire != wire:
            continue
        op = cm.PRE[l.index] if l.block == "pre" else cm.FF_BLOCKS[l.block][l.index]
        if op[0] == "R":
            desc = "input"
        elif op[0] == "CX":
            desc = "CNOT control" if op[1] == wire else "CNOT target"
        else:
            G = op[1]
            if np.allclose(G, cm.H):
                desc = "H"
            elif np.allclose(G, cm.X):
                desc = "X"
            elif np.allclose(G, cm.Z):
                desc = "Z"
            elif np.allclose(G, cm.P(-pi / 4)) and op[3] == "Tdg":
                desc = "T†"
            else:
                desc = f"P({np.angle(G[1, 1]) / pi:+.3f}pi)"
        seq.append((desc, l, l.op))
    return seq


def build_mapping():
    markers, glyphs, size = read_figure()
    rows, ok = [], True
    gid = 0
    for wire in WIRES:
        ms = sorted((m for m in markers if m["wire"] == wire), key=lambda m: m["x"])
        seq = model_sequence(wire)
        if len(ms) != len(seq):
            raise SystemExit(f"{wire}: {len(ms)} markers in the figure, {len(seq)} model locations")
        for k, (m, (desc, loc, label)) in enumerate(zip(ms, seq), 1):
            gid += 1
            left = [g for g in glyphs if g["wire"] == wire and g["x"] < m["x"]]
            fig = max(left, key=lambda g: g["x"])["type"] if left else "input"
            match = fig == desc
            ok &= match
            block = "pre" if loc is None else loc.block
            rows.append({"marker": gid, "marker_id": f"{wire}-{k}", "wire": wire, "index_on_wire": k,
                         "x_pdf": round(m["x"], 2), "y_pdf": round(m["y"], 2), "figure_gate_before": fig,
                         "model_op_before": "input (before any gate)" if loc is None else label,
                         "model_block": block, "model_index": "" if loc is None else loc.index,
                         "segment": "A prepare" if (loc is None or desc == "input") else loc.segment,
                         "glyph_matches_model": match})
    return rows, ok, markers, size


def annotate(rows, size, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pdf2image import convert_from_path
    dpi = 200
    img = convert_from_path(str(FIGURE), dpi=dpi)[0]
    s = dpi / 72
    fig = plt.figure(figsize=(img.width / 100, img.height / 100 + 0.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    for r in rows:
        ax.text(r["x_pdf"] * s, (r["y_pdf"] - 9.5) * s, str(r["marker"]), ha="center", va="bottom", fontsize=9,
                color="#0e3d7e", fontweight="bold")
    ax.set_axis_off()
    fig.savefig(out_png, dpi=100, metadata={"Software": None})
    plt.close(fig)


def main():
    rows, ok, markers, size = build_mapping()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    with open(HERE / "results" / "marker_mapping.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        annotate(rows, size, HERE / "figures" / "markers_annotated.png")
    except Exception as exc:          # pdf2image needs the poppler binaries
        print(f"annotated image not redrawn ({type(exc).__name__}: {exc}); the saved one is kept")
    per = {w: sum(r["wire"] == w for r in rows) for w in WIRES}
    print(f"{len(markers)} markers read from {FIGURE.name}: {per}")
    print(f"glyph before each marker matches the model operation: {sum(r['glyph_matches_model'] for r in rows)}/{len(rows)}")
    raise SystemExit(0 if ok and len(rows) == 45 else 1)


if __name__ == "__main__":
    main()
