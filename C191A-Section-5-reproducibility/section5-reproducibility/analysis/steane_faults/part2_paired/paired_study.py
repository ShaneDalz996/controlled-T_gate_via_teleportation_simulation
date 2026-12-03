"""Part 2, paired comparison on the 45 red markers of the report's unencoded fault figure.

Run from the project root:

    python analysis/steane_faults/part2_paired/paired_study.py

Design (Tony, 2026-12-02):
  * Locations: the 45 markers of Overleaf/figures/ct-unencoded-fault-circuit-only.pdf
    (extract_markers.py maps each marker to the operation just before it).
  * Each marker gets X and, separately, Z: 90 paired cases per input.
  * Inputs: |++> and (|00> + i|11>)/sqrt2.
  * Each run of each version contains exactly one injected Pauli. The two versions use the
    same logical wire, the same position (right after the corresponding operation) and the
    same Pauli. Inside an encoded block the Pauli acts on physical d3. A fault at the input
    end of a wire acts before encoding. The CT and the CS in C_m use the same gate
    decomposition in both versions (the one drawn in the figure). A fault after a
    conditional gate of C_m acts only in the Bell branches in which that gate runs.
  * Success probability: probability of measuring 00 after Bob's output is sent through the
    inverse of the ideal CT and the inverse of the input preparation. Main rule (as in the
    draft methods text): for a fault after a conditional gate of C_m the probability is taken
    over the Bell branches in which that gate runs; for all other faults over all 16 branches.
    The value over all 16 branches is also reported for every fault. Both rules are applied
    identically to both versions.

Simulation (Qiskit Aer):
  * Unencoded: the six-qubit circuit with the figure's gates.
  * Steane: as in the six-stage study, in two layers. A fault inside an encoded block runs
    through a physical Aer probe of the two interacting blocks (encoders, the transversal
    gates, one syndrome round with lookup recovery on each block, decoders, with reference
    Bell pairs); the probe returns the residual logical Pauli, which then enters the same
    six-qubit circuit before the corresponding logical gates. A fault on a decoded d3 (inside
    or after the physical CT, inside C_m) enters the six-qubit circuit directly.
  * Six-qubit runs: (1) exact, one statevector per Bell branch with that branch's C_m, giving
    P(branch and 00) for all 16 branches; (2) sampled, 4096 shots with mid-circuit
    measurement and if_test feedforward, kept as raw counts.
  * Cross-check: every exact value is compared with circuit_model.py, where the Steane fault
    is propagated through the whole gate-level circuit (not through the probes).
Input: results/marker_mapping.csv from extract_markers.py (needs pdfplumber; the saved file is
used if present, so this script needs only Qiskit, Aer and NumPy).
Outputs: results/ (mapping, probes, per-branch probabilities, raw counts, per-point results,
summaries, run log); at the end make_paired_outputs.py rebuilds figures/paired_pass_rates.{png,pdf}
and report/ (English analysis, tables) from those CSV files.
"""
import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from math import pi, sqrt
from pathlib import Path

import numpy as np
import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import StatePreparation
from qiskit_aer import AerSimulator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import circuit_model as cm  # noqa: E402
import make_paired_outputs  # noqa: E402
from part_validation import _gate, _pauli, _qiskit_from_ops, bare_circuit  # noqa: E402

INPUTS = {"++": np.array([1, 1, 1, 1]) / 2, "ent": np.array([1, 0, 0, 1j]) / sqrt(2)}
INPUT_LABEL = {"++": "|++>", "ent": "(|00> + i|11>)/sqrt2"}
SHOTS = 4096
SEED = 191
FF_RUNS = {"t1": lambda m: m[1], "t2": lambda m: m[3], "s1": lambda m: m[0], "s2": lambda m: m[2]}


# ----------------------------------------------------------------------------- alignment
def steane_alignment(row):
    """Steane injection point for one marker: the model Location, and how Aer evaluates it."""
    wire, block = row["wire"], row["model_block"]
    idx = None if row["model_index"] == "" else int(row["model_index"])
    op = row["model_op_before"]
    i = wire[1]
    if block != "pre":                                          # inside C_m: decoded d3
        loc = next(l for l in cm.steane_locations() if l.kind == "bare" and l.block == block
                   and l.index == idx and l.wire == wire)
        return {"loc": loc, "route": "direct", "where": f"{wire}.d3 (decoded), after {op} in C_m"}
    if idx is not None and idx in cm.CT_RANGE:                  # inside the physical CT: decoded d3
        loc = next(l for l in cm.steane_locations() if l.kind == "bare" and l.block == "pre"
                   and l.index == idx and l.wire == wire)
        return {"loc": loc, "route": "direct", "where": f"{wire}.d3 (decoded), after {op} of the physical CT"}
    seg_a = [k for k, s in enumerate(cm.STEANE_SEG) if s == "A prepare"]
    last_r = max(k for k in seg_a if cm.STEANE_OPS[k][0] == "R")
    if op.startswith("input") or op.startswith("R "):           # input end: before encoding
        loc = cm.Location("steane", "frame", last_r, f"{wire}.d3", "A prepare", "input, before encoding")
        kind = "alice" if wire.startswith("q") else "bell"
        what = "input qubit" if wire.startswith("q") else "|0> on d3"
        return {"loc": loc, "route": f"{kind} probe", "where": f"{wire}.d3 ({what}), before the encoder"}
    if op.startswith("H a"):
        target = ("H", f"{wire}.d3")
        kind, after = "bell", "transversal H, before the transversal CNOT and Q"
    elif op.startswith("CX a"):
        a, b = op.split()[1].split("->")
        target = ("CX", f"{a}.d3", f"{b}.d3")
        kind, after = "bell", f"transversal CNOT {a}->{b}, before Q on {a} and {b}"
    elif op.startswith("CX q"):
        q, a = op.split()[1].split("->")
        target = ("CX", f"{q}.d3", f"{a}.d3")
        kind, after = "alice", f"transversal CNOT {q}->{a}, before Alice's Q"
    elif op.startswith("H q"):
        target = ("H", f"{wire}.d3")
        kind, after = "alice", "transversal H, before Alice's Q"
    else:
        raise ValueError(op)
    k = cm.STEANE_OPS.index(target)
    loc = cm.Location("steane", "frame", k, f"{wire}.d3", cm.STEANE_SEG[k], cm._describe(target))
    return {"loc": loc, "route": f"{kind} probe", "where": f"{wire}.d3, after the {after}"}


def unencoded_injection(row, pauli):
    if row["model_index"] == "":                                 # q input: before any gate
        return [("pre", 0, row["wire"], pauli)]
    return [(row["model_block"], int(row["model_index"]), row["wire"], pauli)]


def unencoded_location(row):
    if row["model_index"] == "":
        return cm.Location("unencoded", "bare", 0, row["wire"], "A prepare", "input (before any gate)")
    return next(l for l in cm.unencoded_locations() if l.block == row["model_block"]
                and l.index == int(row["model_index"]) and l.wire == row["wire"])


# ----------------------------------------------------------------------------- probes
def probe_ops(kind, i):
    """Two interacting blocks with reference Bell pairs on their d3 (same scheme as part_validation V2)."""
    scratch = (0, 1, 2, 4, 5, 6)
    x, y = (f"a{i}", f"b{i}") if kind == "bell" else (f"q{i}", f"a{i}")
    R = lambda b: [("R", f"{b}.d{k}") for k in scratch]
    if kind == "bell":
        gates = [("H", f"{x}.d{k}") for k in range(7)] + [("CX", f"{x}.d{k}", f"{y}.d{k}") for k in range(7)]
        undo = [("CX", f"{x}.d3", f"{y}.d3"), ("H", f"{x}.d3")]
    else:
        gates = [("CX", f"{x}.d{k}", f"{y}.d{k}") for k in range(7)] + [("H", f"{x}.d{k}") for k in range(7)]
        undo = [("H", f"{x}.d3"), ("CX", f"{x}.d3", f"{y}.d3")]
    pre = [("H", "r1"), ("CX", "r1", f"{x}.d3"), ("H", "r2"), ("CX", "r2", f"{y}.d3")]
    body = R(x) + R(y) + cm._encoder(x) + cm._encoder(y) + gates + cm._qround(x) + cm._qround(y) \
        + cm._decoder(x) + cm._decoder(y)
    post = undo + [("CX", "r1", f"{x}.d3"), ("H", "r1"), ("CX", "r2", f"{y}.d3"), ("H", "r2")]
    finals = [f"{x}.d3", "r1", f"{y}.d3", "r2"]
    return pre + body + post, finals, (x, y), len(pre)


def run_probe(sim, kind, i, align, pauli):
    ops, finals, (x, y), n_pre = probe_ops(kind, i)
    target = align["loc"]
    if target.op == "input, before encoding":
        k = n_pre + 11                       # last of the 12 scratch preparations, before both encoders
        assert ops[k][0] == "R" and ops[k + 1] == cm._encoder(x)[0]
    else:
        k = ops.index(cm.STEANE_OPS[target.index])
    qc, regs, out = _qiskit_from_ops(ops, finals, [(k, target.wire, pauli)])
    counts = sim.run(qc, shots=8, seed_simulator=SEED).result().get_counts().int_outcomes()
    if len(counts) != 1:
        raise RuntimeError(f"probe not deterministic: {kind} {i} {target.wire} {pauli}: {counts}")
    word = next(iter(counts))
    bit = lambda c: (word >> qc.find_bit(c).index) & 1
    fin = [bit(out[j]) for j in range(4)]
    res_x, res_y = cm.pauli_name(fin[0], fin[1]), cm.pauli_name(fin[2], fin[3])
    syn = {f"{b}": "".join(str(bit(regs[(b, kd)][j])) for kd in ("sx", "sz") for j in (2, 1, 0))
           for b in (x, y)}
    return {"blocks": (x, y), "residual": (res_x, res_y), "syndrome": syn, "raw_word": format(word, "b"),
            "probe_op_index": k}


def residual_injections(kind, blocks, residual):
    """Residual Pauli R (actual = logical gates * R) enters before the logical gates."""
    idx = 3 if kind == "bell" else 12      # after the |0> preparations / just before Alice's CNOTs
    return [("pre", idx, w, p) for w, p in zip(blocks, residual) if p != "I"]


# ----------------------------------------------------------------------------- six-qubit runs
def branch_circuits(injections, psi):
    """16 circuits; circuit m applies branch m's C_m unconditionally and saves the statevector."""
    names = ["q1", "a1", "q2", "a2", "b1", "b2"]
    prep = transpile(QuantumCircuit(2).compose(StatePreparation(psi / np.linalg.norm(psi))),
                     basis_gates=["u", "cx"], optimization_level=0)
    pre_inj, ff_inj = {}, {}
    for seg, idx, w, p in injections:
        (pre_inj if seg == "pre" else ff_inj).setdefault((seg, idx), []).append((w, p))
    out = []
    for m in range(16):
        bits = tuple((m >> (3 - j)) & 1 for j in range(4))          # s1 t1 s2 t2
        qr = QuantumRegister(6, "w")
        W = dict(zip(names, qr))
        qc = QuantumCircuit(qr)
        qc.compose(prep, qubits=[W["q2"], W["q1"]], inplace=True)
        for i, op in enumerate(cm.PRE):
            _gate(qc, op, W)
            for w, p in pre_inj.get(("pre", i), ()):
                _pauli(qc, W[w], p)
        for name in ("t1", "t2", "s1", "s2"):
            if not FF_RUNS[name](bits):
                continue
            for j, op in enumerate(cm.FF_BLOCKS[name]):
                _gate(qc, op, W)
                for w, p in ff_inj.get((name, j), ()):
                    _pauli(qc, W[w], p)
        qc.cp(-pi / 4, W["b1"], W["b2"])
        qc.compose(prep.inverse(), qubits=[W["b2"], W["b1"]], inplace=True)
        qc.save_statevector()
        out.append((bits, qc))
    return out


def branch_probabilities(sim, injections, psi):
    circs = branch_circuits(injections, psi)
    res = sim.run([c for _, c in circs], shots=1).result()
    probs = []
    for k, (bits, _) in enumerate(circs):
        sv = np.asarray(res.data(k)["statevector"])
        idx = sum(b << q for q, b in enumerate(bits))                  # q1 a1 q2 a2 = qubits 0..3, b1 b2 = 0
        probs.append((bits, float(abs(sv[idx]) ** 2), float(sum(abs(sv[j]) ** 2 for j in range(len(sv))
                                                                 if (j & 15) == idx))))
    return probs


def model_branches(maps, psi):
    psi = psi / np.linalg.norm(psi)
    ideal = cm.U_CT @ psi
    return [float(abs(np.vdot(ideal, M @ psi)) ** 2) for M in maps]


# ----------------------------------------------------------------------------- main
def load_mapping():
    """results/marker_mapping.csv (written by extract_markers.py from the figure PDF).

    Reading the saved file keeps this script free of pdfplumber. If the file is missing it is
    rebuilt from the PDF."""
    path = HERE / "results" / "marker_mapping.csv"
    if path.exists():
        with open(path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["marker"] = int(r["marker"])
            r["glyph_matches_model"] = r["glyph_matches_model"] == "True"
    else:
        import extract_markers
        rows, _, _, _ = extract_markers.build_mapping()
    if len(rows) != 45 or not all(r["glyph_matches_model"] for r in rows):
        raise SystemExit("marker mapping incomplete: run extract_markers.py")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", type=int, default=SHOTS)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = [f"paired_study.py started {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
           f"Python {platform.python_version()}, Qiskit {qiskit.__version__}, Aer {qiskit_aer.__version__}, "
           f"NumPy {np.__version__}"]
    rows = load_mapping()
    sim = AerSimulator(method="statevector")

    # alignment table
    mapping = []
    for r in rows:
        a = steane_alignment(r)
        r["steane"] = a
        mapping.append({"marker": r["marker"], "marker_id": r["marker_id"], "wire": r["wire"],
                        "figure_gate_before": r["figure_gate_before"],
                        "unencoded_injection": (f"input of {r['wire']} (before any gate)" if r["model_index"] == ""
                                                else f"input |0> of {r['wire']} (before any gate)"
                                                if r["model_op_before"].startswith("R ")
                                                else f"{r['wire']}, after {r['model_op_before']}"),
                        "steane_injection": a["where"], "steane_segment": a["loc"].segment,
                        "steane_op_index": a["loc"].index if a["loc"].kind == "frame" else f"{a['loc'].block}:{a['loc'].index}",
                        "steane_evaluation": a["route"],
                        "conditional_on": {"t1": "t1 = 1", "t2": "t2 = 1", "s1": "s1 = 1", "s2": "s2 = 1"}.get(r["model_block"], ""),
                        "x_pdf": r["x_pdf"], "y_pdf": r["y_pdf"]})
    write(args.out / "paired_mapping.csv", mapping)

    # probes
    probes, probe_rows = {}, []
    for r in rows:
        a = r["steane"]
        if a["route"] == "direct":
            continue
        kind = a["route"].split()[0]
        for pauli in "XZ":
            pr = run_probe(sim, kind, r["wire"][1], a, pauli)
            probes[(r["marker"], pauli)] = (kind, pr)
            probe_rows.append({"marker": r["marker"], "marker_id": r["marker_id"], "pauli": pauli, "probe": kind,
                               "blocks": " ".join(pr["blocks"]), "injected_on": a["loc"].wire,
                               "probe_op_index": pr["probe_op_index"],
                               "syndrome_sx_sz": "; ".join(f"{b} {s[:3]}/{s[3:]}" for b, s in pr["syndrome"].items()),
                               "residual_before_logical_gates": " ".join(f"{b}:{p}" for b, p in zip(pr["blocks"], pr["residual"])),
                               "raw_word": pr["raw_word"]})
    write(args.out / "probes.csv", probe_rows)
    log.append(f"probes: {len(probe_rows)} Steane faults inside encoded blocks, every probe deterministic (8 shots)")

    # six-qubit runs
    results, branch_rows, raw_rows, worst, worst_z = [], [], [], 0.0, 0.0
    shot_jobs = []
    for inp, psi in INPUTS.items():
        for r in rows:
            for pauli in "XZ":
                pair = {}
                for version in ("unencoded", "steane"):
                    if version == "unencoded":
                        inj = unencoded_injection(r, pauli)
                        model_maps = cm.evaluate([(unencoded_location(r), pauli)])[0]
                        logical = f"{pauli} on {r['wire']}"
                    else:
                        a = r["steane"]
                        if a["route"] == "direct":
                            inj = [(a["loc"].block, a["loc"].index, r["wire"], pauli)]
                            logical = f"{pauli} on {r['wire']}.d3 (decoded)"
                        else:
                            kind, pr = probes[(r["marker"], pauli)]
                            inj = residual_injections(kind, pr["blocks"], pr["residual"])
                            logical = "residual " + " ".join(f"{b}:{p}" for b, p in zip(pr["blocks"], pr["residual"]))
                        model_maps = cm.evaluate([(a["loc"], pauli)])[0]
                    probs = branch_probabilities(sim, inj, psi)
                    model = model_branches(model_maps, psi)
                    for (bits, p_pass, p_branch), mval in zip(probs, model):
                        worst = max(worst, abs(p_pass - mval))
                        branch_rows.append({"input": inp, "marker": r["marker"], "pauli": pauli, "version": version,
                                            "bell_outcome_s1t1s2t2": "".join(map(str, bits)),
                                            "p_branch": f"{p_branch:.10f}", "p_branch_and_00": f"{p_pass:.10f}",
                                            "model_p_branch_and_00": f"{mval:.10f}"})
                    total = sum(p for _, p, _ in probs)
                    cond = r["model_block"] if r["model_block"] != "pre" else None
                    if cond:
                        sel = [(p, b) for bits, p, b in probs if FF_RUNS[cond](bits)]
                        conditional = sum(p for p, _ in sel) / sum(b for _, b in sel)
                    else:
                        conditional = total
                    pair[version] = {"pass": total, "pass_executing": conditional, "model": sum(model), "logical": logical,
                                     "injections": inj}
                    shot_jobs.append((inp, r["marker"], pauli, version, inj))
                results.append({"input": inp, "marker": r["marker"], "marker_id": r["marker_id"], "pauli": pauli,
                                "unencoded_injection": mapping[r["marker"] - 1]["unencoded_injection"],
                                "steane_injection": mapping[r["marker"] - 1]["steane_injection"],
                                "steane_logical_effect": pair["steane"]["logical"],
                                "conditional_on": mapping[r["marker"] - 1]["conditional_on"],
                                "unencoded_success": pair["unencoded"]["pass_executing"],
                                "steane_success": pair["steane"]["pass_executing"],
                                "difference_pp": 100 * (pair["steane"]["pass_executing"] - pair["unencoded"]["pass_executing"]),
                                "unencoded_pass_all_branches": pair["unencoded"]["pass"],
                                "steane_pass_all_branches": pair["steane"]["pass"],
                                "unencoded_model_all_branches": pair["unencoded"]["model"],
                                "steane_model_all_branches": pair["steane"]["model"]})
    log.append(f"exact per-branch probabilities: {len(branch_rows)} values, max |Aer - circuit_model| = {worst:.1e}")

    # sampled runs with mid-circuit measurement
    circs = [bare_circuit(inj, psi=INPUTS[inp], deferred=False) for inp, _, _, _, inj in shot_jobs]
    res = sim.run(transpile(circs, sim, optimization_level=0), shots=args.shots, seed_simulator=SEED).result()
    shot_pass = {}
    block_of = {r["marker"]: r["model_block"] for r in rows}
    for j, (inp, marker, pauli, version, _) in enumerate(shot_jobs):
        qc = circs[j]
        m_reg = next(r for r in qc.cregs if r.name == "m")
        o_reg = next(r for r in qc.cregs if r.name == "out")
        mo = [qc.find_bit(b).index for b in m_reg]
        oo = [qc.find_bit(b).index for b in o_reg]
        cond = block_of[marker] if block_of[marker] != "pre" else None
        tally = [0, 0, 0, 0]                       # 00 all, shots all, 00 executing, shots executing
        for key, c in sorted(res.get_counts(j).int_outcomes().items()):
            m = "".join(str((key >> o) & 1) for o in mo)
            o = "".join(str((key >> b) & 1) for b in oo)
            raw_rows.append({"input": inp, "marker": marker, "pauli": pauli, "version": version,
                             "bell_outcome_s1t1s2t2": m, "out_b1b2": o, "count": c})
            runs = cond is None or FF_RUNS[cond](tuple(int(ch) for ch in m))
            tally[0] += c if o == "00" else 0
            tally[1] += c
            tally[2] += c if (o == "00" and runs) else 0
            tally[3] += c if runs else 0
        shot_pass[(inp, marker, pauli, version)] = tally
    for r in results:
        for v in ("unencoded", "steane"):
            a, n, ae, ne = shot_pass[(r["input"], r["marker"], r["pauli"], v)]
            r[f"{v}_shots_00_executing"] = f"{ae}/{ne}"
            r[f"{v}_shots_00_all_branches"] = f"{a}/{n}"
            for k, nn, p in ((ae, ne, r[f"{v}_success"]), (a, n, r[f"{v}_pass_all_branches"])):
                # Exact boundary probabilities can stray outside [0, 1] by roundoff.
                variance = max(0.0, p * (1 - p) / nn)
                z = abs(k / nn - p) / max(sqrt(variance), 0.5 / nn)
                worst_z = max(worst_z, z)
    log.append(f"sampled runs: {len(shot_jobs)} x {args.shots} shots with mid-circuit measurement and if_test; "
               f"largest deviation from the exact pass rate {worst_z:.2f} standard deviations (both statistics)")

    write(args.out / "paired_results.csv", [{k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()}
                                            for r in results])
    write(args.out / "branch_probabilities.csv", branch_rows)
    write(args.out / "raw_counts.csv", raw_rows)

    summary = []
    rules = (("main: C_m faults counted in the branches where the gate runs", "success"),
             ("all 16 branches", "pass_all_branches"))
    for inp in INPUTS:
        rr = [r for r in results if r["input"] == inp]
        for rule, key in rules:
            ku, ks = f"unencoded_{key}", f"steane_{key}"
            u = float(np.mean([r[ku] for r in rr]))
            s_ = float(np.mean([r[ks] for r in rr]))
            summary.append({"input": INPUT_LABEL[inp], "rule": rule, "pairs": len(rr), "unencoded_mean": f"{u:.4f}",
                            "steane_mean": f"{s_:.4f}", "difference_pp": f"{100 * (s_ - u):+.1f}",
                            "steane_better": sum(r[ks] > r[ku] + 1e-9 for r in rr),
                            "equal": sum(abs(r[ks] - r[ku]) <= 1e-9 for r in rr),
                            "unencoded_better": sum(r[ku] > r[ks] + 1e-9 for r in rr),
                            "unencoded_pass_1": sum(r[ku] > 1 - 1e-9 for r in rr),
                            "steane_pass_1": sum(r[ks] > 1 - 1e-9 for r in rr)})
    write(args.out / "paired_summary.csv", summary)
    for s in summary:
        log.append(f"{s['input']:<22} {s['rule'][:36]:<36} unencoded {s['unencoded_mean']}  Steane {s['steane_mean']}  "
                   f"(Steane better {s['steane_better']}, equal {s['equal']}, unencoded better {s['unencoded_better']})")
    ok = worst < 1e-9 and worst_z < 5
    log.append(f"checks {'passed' if ok else 'FAILED'} ({time.time() - t0:.0f}s)")
    (args.out / "run_log.txt").write_text("\n".join(log) + "\n")
    (args.out / "environment.json").write_text(json.dumps({
        "python": platform.python_version(), "qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
        "numpy": np.__version__, "seed": SEED, "shots": args.shots}, indent=1) + "\n")
    if ok and args.out == HERE / "results":
        make_paired_outputs.build(args.out, HERE / "figures", HERE / "report")
        log.append("figure, tables and English text rebuilt by make_paired_outputs.py")
        (args.out / "run_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    raise SystemExit(0 if ok else 1)


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
