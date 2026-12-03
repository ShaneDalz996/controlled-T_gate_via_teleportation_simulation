"""Plot success and failure probabilities from the original fixed-fault data."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

source, pdf = map(Path, sys.argv[1:3])
with source.open(encoding="utf-8-sig", newline="") as file:
    records = {
        (row["case"], row["pauli"], row["version"]): row
        for row in csv.DictReader(file) if row["applicable"] == "True"
    }

cases = [
    ("B1", "X", r"$X$ before resource $CT$"),
    ("B4", "X", r"$X$ during Bob's wait"),
    ("B4", "Z", r"$Z$ during Bob's wait"),
    ("B5", "X", r"$X$ before feedforward"),
]
fields = [
    ("P_++", r"$|++\rangle$"),
    ("P_ent", r"$(|00\rangle+i|11\rangle)/\sqrt{2}$"),
]
arms = [
    ("unencoded", "Unencoded", .19),
    ("steane", "Steane", -.19),
]
success_color = "#06784e"
failure_color = "#b92039"

style = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
}
with plt.rc_context(style):
    fig, (labels, *panels) = plt.subplots(
        1, 3, sharey=True, figsize=(7.45, 3.35),
        gridspec_kw={"width_ratios": [1.86, 1.72, 1.72]},
    )
    fig.subplots_adjust(left=.025, right=.985, bottom=.16, top=.86, wspace=.095)

    positions = list(reversed(range(len(cases))))
    for ax in (labels, *panels):
        ax.set_ylim(-.49, 3.49)
        ax.set_axis_off()
        for divider in (.5, 1.5, 2.5):
            ax.axhline(divider, color=".88", linewidth=.60, zorder=0)

    labels.set_xlim(0, 1)
    labels.set_title("Error location", loc="left", fontsize=12.5, pad=8)
    labels.set_title("Circuit", loc="right", fontsize=12.5, pad=8)
    for position, (_, _, label) in zip(positions, cases):
        labels.text(0, position, label, va="center", fontsize=10.8)
        for _, arm_label, offset in arms:
            labels.text(.995, position + offset, arm_label, ha="right",
                        va="center", fontsize=9.35, color=".22")

    for ax, (field, title) in zip(panels, fields):
        ax.set_xlim(0, 100)
        ax.set_title("Input " + title, fontsize=12.5, pad=8)
        for position, (case, pauli, _) in zip(positions, cases):
            for version, _, offset in arms:
                success = 100 * float(records[case, pauli, version][field])
                y = position + offset
                segments = [
                    (0, success, success_color, "white"),
                    (success, 100 - success, failure_color, "white"),
                ]
                for start, width, color, text_color in segments:
                    if width > 0:
                        ax.barh(y, width, left=start, height=.30, color=color,
                                edgecolor=".42", linewidth=.5, clip_on=False)
                        label = "100%" if width == 100 else f"{width:.1f}%"
                        ax.text(start + width / 2, y, label, ha="center", va="center",
                                fontsize=9.8, color=text_color)

    handles = [
        Patch(facecolor=success_color, edgecolor=".42", label="Success"),
        Patch(facecolor=failure_color, edgecolor=".42", label="Failure"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.674, .015),
               frameon=False, ncol=2, columnspacing=1.8, handlelength=1.25)
    fig.savefig(pdf)
    plt.close(fig)
