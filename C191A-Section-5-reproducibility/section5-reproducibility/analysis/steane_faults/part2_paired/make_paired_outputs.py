"""Figure, tables and English text for the paired 45-marker study, from the CSV files only.

    python analysis/steane_faults/part2_paired/make_paired_outputs.py

Reads results/paired_mapping.csv, paired_results.csv, paired_summary.csv, probes.csv and
writes figures/paired_pass_rates.{png,pdf}, report/paired_analysis.md,
report/paired_points.md, report/paired_summary_table.tex, report/paired_points_table.tex.
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, NA = "#191919", "#666666", "#efefef"
C_DIFF = "#f47230"
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
       "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
INPUTS = [("++", "|++⟩", "|++\\rangle"), ("ent", "(|00⟩ + i|11⟩)/√2", "(|00\\rangle + i|11\\rangle)/\\sqrt{2}")]
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fmt(v):
    v = float(v)
    return "1" if v > 1 - 5e-4 else "0" if v < 5e-4 else f"{v:.2f}".lstrip("0")


def figure(res, mapping, summary, figs):
    wires = [m["wire"] for m in mapping]
    fig, axes = plt.subplots(2, 1, figsize=(16, 6.2), gridspec_kw={"hspace": 0.7})
    rows = [("unencoded", "X"), ("steane", "X"), ("unencoded", "Z"), ("steane", "Z")]
    for ax, (key, label, _) in zip(axes, INPUTS):
        rr = {(int(r["marker"]), r["pauli"]): r for r in res if r["input"] == key}
        for i, (ver, p) in enumerate(rows):
            for m in range(1, 46):
                r = rr[(m, p)]
                v = float(r[f"{ver}_success"])
                ax.add_patch(plt.Rectangle((m - 1, i), 1, 1, fc=CMAP(v), ec="white", lw=1))
                ax.text(m - 0.5, i + 0.5, fmt(v), ha="center", va="center", fontsize=6.2,
                        color="white" if v > 0.55 else INK)
                if ver == "steane" and float(r["difference_pp"]) > 1e-7:
                    ax.add_patch(plt.Rectangle((m - 1 + 0.06, i + 0.06), 0.88, 0.88, fc="none", ec=C_DIFF, lw=1.6))
        start = 0
        for k in range(1, 46):
            if k == 45 or wires[k] != wires[start]:
                end = k if k < 45 else 45
                ax.text((start + end) / 2, -0.12, wires[start], ha="center", va="bottom", fontsize=8.5, fontweight="bold")
                if end < 45:
                    ax.axvline(end, color=INK2, lw=1)
                start = k
        ax.axhline(2, color=INK2, lw=1)
        ax.set_xlim(0, 45)
        ax.set_ylim(4, 0)
        ax.set_yticks([0.5, 1.5, 2.5, 3.5], ["X  unencoded", "X  Steane", "Z  unencoded", "Z  Steane"], fontsize=8)
        ax.set_xticks([m - 0.5 for m in range(1, 46)], [str(m) for m in range(1, 46)], fontsize=6.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        s_all = next(s for s in summary if s["input"].startswith("|++") == (key == "++") and s["rule"].startswith("main"))
        ax.set_title(f"Input {label}:   mean success over 90 pairs   unencoded {float(s_all['unencoded_mean']):.3f}   "
                     f"Steane {float(s_all['steane_mean']):.3f}   (Steane higher in {s_all['steane_better']}, equal in "
                     f"{s_all['equal']}, lower in {s_all['unencoded_better']})", loc="left", fontsize=9.5,
                     fontweight="bold", pad=30)
    axes[1].set_xlabel("marker number (see markers_annotated.png); orange outline: Steane higher than unencoded", color=INK2)
    fig.suptitle("Part 2, paired: one X or Z at each red marker of the unencoded fault figure, same logical point in both "
                 "versions\nsuccess = P(00) after CT† and the inverse input preparation; faults inside $C_m$ (markers 20–28, "
                 "35–45) counted in the Bell branches where the gate runs", fontsize=10.5, fontweight="bold", y=1.07)
    fig.savefig(figs / "paired_pass_rates.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(figs / "paired_pass_rates.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "Producer": None, "Creator": None})
    plt.close(fig)


def tables(res, mapping, summary, rep):
    # summary table
    lines = [r"\begin{tabular}{llcccc}", r"\hline",
             r"Input & Statistic & Unencoded & Steane & Difference (pp) & Steane higher / equal \\", r"\hline"]
    for key, _, tex in INPUTS:
        for s in summary:
            if s["input"].startswith("|++") != (key == "++"):
                continue
            rule = (r"\(C_m\) faults: branches where the gate runs" if s["rule"].startswith("main")
                    else "all 16 branches")
            lines.append(f"\\({tex}\\) & {rule} & {float(s['unencoded_mean']):.3f} & {float(s['steane_mean']):.3f} & "
                         f"{s['difference_pp']} & {s['steane_better']} / {s['equal']} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    (rep / "paired_summary_table.tex").write_text("\n".join(lines) + "\n")

    # per-point LaTeX table
    rr = {(r["input"], int(r["marker"]), r["pauli"]): r for r in res}
    lines = [r"\begin{tabular}{rl cccc cccc}", r"\hline",
             r"& & \multicolumn{4}{c}{\(|{+}{+}\rangle\)} & \multicolumn{4}{c}{\((|00\rangle + i|11\rangle)/\sqrt{2}\)} \\",
             r"\# & Unencoded location & U \(X\) & S \(X\) & U \(Z\) & S \(Z\) & U \(X\) & S \(X\) & U \(Z\) & S \(Z\) \\",
             r"\hline"]
    for m in mapping:
        k = int(m["marker"])
        loc = re.sub(r"\b([qab])([12])\b", r"\\(\1_\2\\)", m["unencoded_injection"])
        loc = loc.replace("->", r"\(\to\)").replace("|0>", r"\(|0\rangle\)")
        if m["conditional_on"]:
            loc += f" (if {m['conditional_on']})"
        cells = [fmt(rr[(inp, k, p)][f"{v}_success"]) for inp in ("++", "ent") for p in "XZ" for v in ("unencoded", "steane")]
        lines.append(f"{k} & {loc} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (rep / "paired_points_table.tex").write_text("\n".join(lines) + "\n")

    # per-point Markdown, one table per input
    md = ["# Paired 45-marker study: results per point", "",
          "Success = probability of 00 after the inverse of the ideal CT and of the input preparation. "
          "For faults inside C_m (marked 'if t1 = 1' etc.) the main value is taken over the Bell branches in which "
          "that gate runs; the value over all 16 branches follows in brackets. Marker numbers as in "
          "`figures/markers_annotated.png`.", ""]
    for key, label, _ in INPUTS:
        md += [f"## Input {label}", "",
               "| # | Unencoded location | Steane location | Pauli | Unencoded | Steane | Difference (pp) |",
               "|---:|---|---|:---:|---:|---:|---:|"]
        for m in mapping:
            for p in "XZ":
                r = rr[(key, int(m["marker"]), p)]
                u, s = float(r["unencoded_success"]), float(r["steane_success"])
                if m["conditional_on"]:
                    ua, sa = float(r["unencoded_pass_all_branches"]), float(r["steane_pass_all_branches"])
                    us, ss = f"{u:.3f} [{ua:.3f}]", f"{s:.3f} [{sa:.3f}]"
                else:
                    us, ss = f"{u:.3f}", f"{s:.3f}"
                cond = f" (if {m['conditional_on']})" if m["conditional_on"] else ""
                md.append(f"| {m['marker']} | {m['unencoded_injection']}{cond} | {m['steane_injection']} | {p} | "
                          f"{us} | {ss} | {float(r['difference_pp']):+.1f} |")
        for s in [s for s in summary if s["input"].startswith("|++") == (key == "++")]:
            md.append(f"| | **mean, {s['rule']}** | | | **{float(s['unencoded_mean']):.4f}** | "
                      f"**{float(s['steane_mean']):.4f}** | **{s['difference_pp']}** |")
        md.append("")
    (rep / "paired_points.md").write_text("\n".join(md))


def analysis(res, mapping, summary, probes, rep):
    S = {(s["input"], s["rule"][:4]): s for s in summary}
    a = lambda inp, rule="main": S[(inp, rule[:4])]
    pp, ee = "|++>", "(|00> + i|11>)/sqrt2"
    corrected = sorted({int(m["marker"]) for m in mapping
                        if m["steane_evaluation"] != "direct" and not m["steane_injection"].endswith("before the encoder")})
    n_corr = 2 * len(corrected)
    u_pass = {inp: sum(float(r["unencoded_success"]) > 1 - 1e-9 for r in res
                       if r["input"] == inp and int(r["marker"]) in corrected) for inp in ("++", "ent")}
    inputs_end = [int(m["marker"]) for m in mapping if m["steane_injection"].endswith("before the encoder")]
    decoded = [int(m["marker"]) for m in mapping if m["steane_evaluation"] == "direct"]
    ff = [int(m["marker"]) for m in mapping if m["conditional_on"]]
    rng = lambda xs: ", ".join(str(x) for x in xs)

    def spans(xs):
        out, start = [], xs[0]
        for a_, b_ in zip(xs, xs[1:] + [None]):
            if b_ != a_ + 1:
                out.append(f"{start}–{a_}" if a_ > start else str(a_))
                start = b_
        return " and ".join(out)

    md = f"""# Paired single-fault comparison on the 45 markers of the unencoded fault figure

*Draft text for the report, generated from `results/`. Marker numbers refer to
`figures/markers_annotated.png`.*

We repeated the paired comparison on the 45 fault locations marked in the unencoded fault
figure. Each marker received an \\(X\\) and, in a separate run, a \\(Z\\), giving 90 paired cases
for each of the inputs \\(\\lvert{{+}}{{+}}\\rangle\\) and \\((\\lvert00\\rangle + i\\lvert11\\rangle)/\\sqrt{{2}}\\).
In each pair, the Steane circuit received the same Pauli on the same logical wire, directly after
the corresponding operation. Inside an encoded block the Pauli acted on the physical qubit
\\(d_3\\). A fault at the input end of a wire acted after input preparation and before encoding.
Both circuits wrote \\(CT\\) and the \\(CS\\) in \\(C_m\\) with the same CNOT and phase-gate
decomposition. We sent Bob's output through the inverse of the ideal \\(CT\\) and of the input
preparation and took the probability of measuring \\(00\\) as the success probability. For a fault
after a conditional gate of \\(C_m\\), the fault was present only in the Bell outcomes that apply that
gate, and the success probability was taken over those outcomes. All other faults were averaged
over all 16 outcomes. The same rule was used for both circuits.

| Input | Unencoded | Steane | Difference |
|---|---:|---:|---:|
| \\(\\lvert{{+}}{{+}}\\rangle\\) | {float(a(pp)['unencoded_mean']):.3f} | {float(a(pp)['steane_mean']):.3f} | {a(pp)['difference_pp']} pp |
| \\((\\lvert00\\rangle + i\\lvert11\\rangle)/\\sqrt{{2}}\\) | {float(a(ee)['unencoded_mean']):.3f} | {float(a(ee)['steane_mean']):.3f} | {a(ee)['difference_pp']} pp |

The Steane circuit was never worse. It did better in {a(pp)['steane_better']} pairs for
\\(\\lvert{{+}}{{+}}\\rangle\\) and in {a(ee)['steane_better']} for the entangled input, and gave the same value in the
others. All the differences come from the {len(corrected)} markers where the fault sits in an encoded
block and a recovery round follows (markers {rng(corrected)}): the gates that prepare the resource
Bell pairs and Alice's Bell-basis gates. In the Steane circuit all {n_corr} of these cases succeeded.
Without encoding, {u_pass['++']} of them still succeeded for \\(\\lvert{{+}}{{+}}\\rangle\\) and {u_pass['ent']} for the
entangled input, because some faults change neither Alice's bits nor Bob's output. One example is a
\\(Z\\) on \\(q_1\\) just before its \\(Z\\)-basis readout (marker 3). Another is an \\(X\\) on \\(q_1\\)
between Alice's CNOT and Hadamard (marker 2), which the Hadamard turns into a harmless \\(Z\\).

The two versions gave identical results at the other markers. At the input end of each wire
(markers {rng(inputs_end)}) the fault acts before encoding, so the code receives a wrong logical
state and has nothing to correct. Inside and after the physical \\(CT\\), and inside \\(C_m\\) (markers
{spans(decoded)}), the Steane circuit acts on decoded qubits with the same gates as the unencoded
circuit. Several of these faults leave a partial success probability, which depends on the input.
Averaged over all 16 outcomes, the faults inside \\(C_m\\) (markers {spans(ff)}) cannot fall below 0.5,
because half of the outcomes never apply the faulty gate. With that average for every fault, the
means become {float(a(pp, 'all ')['unencoded_mean']):.3f} and {float(a(pp, 'all ')['steane_mean']):.3f} for \\(\\lvert{{+}}{{+}}\\rangle\\), and
{float(a(ee, 'all ')['unencoded_mean']):.3f} and {float(a(ee, 'all ')['steane_mean']):.3f} for the entangled input. The differences are unchanged.

All values come from Qiskit Aer. Each fault inside an encoded block first ran through a physical
probe of the two interacting blocks: encoding, the transversal gates, one recovery round on each
block, and decoding. The probe returned the residual logical Pauli. All {len(probes)} probes were
deterministic. The {n_corr} faults followed by recovery left no residual error. Faults before
encoding left the injected Pauli on the logical input. The exact branch probabilities agree with an
independent gate-level Pauli-frame model of the full Steane circuit to \\(10^{{-16}}\\). Sampled runs
with 4096 shots and mid-circuit measurement agree with the exact values within three standard
deviations.

This comparison covers only locations that exist in both circuits. It shows how each version
responds to the same logical fault. It does not include faults in the encoders, syndrome rounds and
decoders that only the Steane circuit has. The whole-circuit enumeration in Part 2(b) treats those.
"""
    (rep / "paired_analysis.md").write_text(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=HERE / "results")
    ap.add_argument("--figures", type=Path, default=HERE / "figures")
    ap.add_argument("--report", type=Path, default=HERE / "report")
    args = ap.parse_args()
    build(args.results, args.figures, args.report)
    print("paired figure, tables and analysis written")


def build(results, figures, report):
    figures.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    res = read(results / "paired_results.csv")
    mapping = read(results / "paired_mapping.csv")
    summary = read(results / "paired_summary.csv")
    probes = read(results / "probes.csv")
    figure(res, mapping, summary, figures)
    tables(res, mapping, summary, report)
    analysis(res, mapping, summary, probes, report)


if __name__ == "__main__":
    main()
