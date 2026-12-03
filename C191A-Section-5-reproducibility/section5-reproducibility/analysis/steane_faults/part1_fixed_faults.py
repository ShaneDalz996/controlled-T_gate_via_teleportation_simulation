"""Part 1: one X or Z fault placed by hand. How often is Bob's output still correct?

Run from the project root:

    python analysis/steane_faults/part1_fixed_faults.py

For 13 hand-picked locations (Bob, Alice, inside the physical CT and inside the
feedforward), each with X and Z, the script computes in both versions
  * P(psi): probability that Bob's output equals CT|psi>, averaged over Alice's 16 outcomes,
    for four inputs (|00>, |++>, the asymmetric input of the 44-qubit runs, and the
    entangled input of the group's script);
  * F_e: pass probability of the reference-Bell-pair test (entanglement fidelity);
  * F_avg = (4 F_e + 1) / 5: P(psi) averaged over Haar-random inputs;
  * how many of the 16 outcomes leave Bob's output exactly right for every input.
Exact values come from circuit_model.py. Every number is recomputed with Qiskit Aer
(Alice's measurement deferred, probability read from the statevector), and the
asymmetric input is also sampled with mid-circuit measurement and if_test feedforward.
Outputs: results/part1/part1_fixed_faults.csv, part1_branches.csv, part1_log.txt.
"""
import argparse
import csv
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_model as cm  # noqa: E402
from part_validation import INPUTS, bare_circuit  # noqa: E402

LABELS = {"00": "|00>", "++": "|++>", "asym": "asymmetric", "ent": "entangled"}


def _bare(index, wire, segment, op, block="pre"):
    return cm.Location("unencoded", "bare", index, wire, segment, op, block)


def cases():
    """(row id, description, Steane location or None, unencoded location or None)."""
    S = lambda seg, wire, **kw: cm.find("steane", seg, wire, **kw)
    U = lambda seg, wire, **kw: cm.find("unencoded", seg, wire, **kw)
    ct_mid_s = next(l for l in cm.steane_locations() if l.kind == "bare" and l.index == 11 and l.wire == "b2")
    ct_mid_u = next(l for l in cm.unencoded_locations() if l.index == 11 and l.wire == "b2" and l.block == "pre")
    ct_out_s = next(l for l in cm.steane_locations() if l.kind == "bare" and l.index == 12 and l.wire == "b1")
    ct_out_u = next(l for l in cm.unencoded_locations() if l.index == 12 and l.wire == "b1" and l.block == "pre")
    ff_s = cm.find("steane", "J feedforward", "b1", last=False, op_prefix="[t1] X")
    ff_u = cm.find("unencoded", "J feedforward", "b1", last=False, op_prefix="[t1] X")
    before_e = cm.STEANE_SEG.index("E Alice Bell gates")
    a1_before = [l for l in cm.steane_locations() if l.wire == "a1.d0" and l.kind == "frame" and l.index < before_e][-1]
    return [
        ("B1", "Bob b1: resource half, before the recovery that precedes CT",
         S("B Bell pairs", "b1.d0"), U("B Bell pairs", "b1")),
        ("B2", "Bob b2: inside the physical CT, between its two CNOTs", ct_mid_s, ct_mid_u),
        ("B3", "Bob b1: just after the physical CT", ct_out_s, ct_out_u),
        ("B4", "Bob b1: encoded storage while waiting for m",
         S("D CT window", "b1.d0", kind="frame"), ct_out_u),
        ("B5", "Bob b1: after decoding, before feedforward", S("I Bob decode", "b1.d3"), ct_out_u),
        ("B6", "Bob b1: inside the feedforward, after X in A (t1 = 1 only)", ff_s, ff_u),
        ("A1", "Alice q1: input block before the Bell-basis gates",
         S("A prepare", "q1.d0"), _bare(12, "q1", "E Alice Bell gates", "before CX q1->a1")),
        ("A2", "Alice a1: resource block before the Bell-basis gates", a1_before, U("B Bell pairs", "a1")),
        ("A3", "Alice a1: after the Bell-basis gates, before Q",
         S("E Alice Bell gates", "a1.d0"), U("E Alice Bell gates", "a1")),
        ("A4", "Alice a1: after Q, before decoding (d0)", S("F Alice recovery", "a1.d0"), None),
        ("A5", "Alice a1: after Q, before decoding (d2)", S("F Alice recovery", "a1.d2"), None),
        ("A6", "Alice a1: decoded d3 just before readout (t1)",
         S("G Alice decode and readout", "a1.d3"), U("E Alice Bell gates", "a1")),
        ("A7", "Alice q1: decoded d3 just before readout (s1)",
         S("G Alice decode and readout", "q1.d3"), U("E Alice Bell gates", "q1")),
    ]


def branch_table(maps):
    """Per outcome m: probability with the Choi input and normalized process fidelity."""
    rows = []
    for m, M in enumerate(maps):
        norm = float(np.real(np.trace(M.conj().T @ M)))
        p_m = norm / 4
        f_m = float(abs(np.trace(cm.U_CT.conj().T @ M)) ** 2 / (4 * norm)) if norm > 1e-15 else 0.0
        rows.append((m, p_m, f_m))
    return rows


def describe(version, loc, pauli, info):
    """What the fault becomes at the logical level."""
    if version == "unencoded" or loc.kind == "bare":
        where = loc.wire if version == "unencoded" else f"{loc.wire}.d3 while the block is decoded"
        return f"physical {pauli} on {where}"
    parts = []
    if info["E_pre"] != "II":
        parts.append(f"logical {info['E_pre']} on (b1, b2) before CT")
    if info["flips"] != "0000":
        parts.append(f"flips Alice's bits m = s1 t1 s2 t2 by {info['flips']}")
    if info["F_out"] != "II":
        parts.append(f"{info['F_out']} on (b1, b2) before feedforward")
    if parts:
        return "; ".join(parts)
    return "removed by an active recovery" if info["active"] else "no logical effect (no recovery acted)"


def injections_for(version, loc, pauli):
    if version == "unencoded":
        return [(loc.block, loc.index, loc.wire, pauli)]
    return cm._steane_injections([(loc, pauli)])[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "part1")
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=191)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, branch_rows, jobs = [], [], []
    for cid, desc, s_loc, u_loc in cases():
        for version, loc in (("unencoded", u_loc), ("steane", s_loc)):
            for pauli in "XZ":
                row = {"case": cid, "description": desc, "version": version, "pauli": pauli}
                if loc is None:
                    row.update({"location": "", "segment": "", "after_op": "", "applicable": False})
                    rows.append(row)
                    continue
                maps, info = cm.evaluate([(loc, pauli)])
                F = cm.entanglement_fidelity(maps)
                br = branch_table(maps)
                row.update({"location": loc.wire, "segment": loc.segment, "after_op": loc.op, "applicable": True,
                            "residual": describe(version, loc, pauli, info),
                            "F_e": F, "F_avg_haar": (4 * F + 1) / 5})
                for name, psi in INPUTS.items():
                    row[f"P_{name}"] = cm.input_pass_probability(maps, psi)
                row["correct_branches"] = sum(1 for _, p, f in br if f > 1 - 1e-9)
                rows.append(row)
                for m, p, f in br:
                    branch_rows.append({"case": cid, "version": version, "pauli": pauli, "m_s1t1s2t2": format(m, "04b"),
                                        "p_branch_choi": f"{p:.6f}", "process_fidelity": f"{f:.6f}"})
                inj = injections_for(version, loc, pauli)
                for name in ("choi",) + tuple(INPUTS):
                    jobs.append((len(rows) - 1, name, inj))

    # Aer recomputation (exact, deferred measurement) and sampled asymmetric input
    sim = AerSimulator(method="statevector")
    circs = [bare_circuit(inj, psi=None if name == "choi" else INPUTS[name]) for _, name, inj in jobs]
    res = sim.run(transpile(circs, sim, optimization_level=0), shots=1).result()
    worst = 0.0
    for j, (ri, name, _) in enumerate(jobs):
        aer = float(res.data(j)["probabilities"][0])
        rows[ri][f"aer_{'F_e' if name == 'choi' else 'P_' + name}"] = aer
        model = rows[ri]["F_e"] if name == "choi" else rows[ri][f"P_{name}"]
        worst = max(worst, abs(aer - model))
    shot_jobs = [(ri, inj) for ri, name, inj in jobs if name == "asym"]
    circs = [bare_circuit(inj, psi=INPUTS["asym"], deferred=False) for _, inj in shot_jobs]
    res = sim.run(transpile(circs, sim, optimization_level=0), shots=args.shots, seed_simulator=args.seed).result()
    worst_z = 0.0
    for j, (ri, _) in enumerate(shot_jobs):
        qc = circs[j]
        offs = [qc.find_bit(b).index for b in [r for r in qc.cregs if r.name == "out"][0]]
        counts = res.get_counts(j).int_outcomes()
        passed = sum(v for k, v in counts.items() if all(((k >> o) & 1) == 0 for o in offs))
        p = rows[ri]["P_asym"]
        z = abs(passed / args.shots - p) / max(sqrt(p * (1 - p) / args.shots), 0.5 / args.shots)
        worst_z = max(worst_z, z)
        rows[ri]["aer_shots_asym"] = f"{passed}/{args.shots}"
        rows[ri]["aer_shots_z"] = round(z, 2)

    fields = ["case", "description", "version", "pauli", "applicable", "location", "segment", "after_op", "residual",
              "F_e", "F_avg_haar", "P_00", "P_++", "P_asym", "P_ent", "correct_branches",
              "aer_F_e", "aer_P_00", "aer_P_++", "aer_P_asym", "aer_P_ent", "aer_shots_asym", "aer_shots_z"]
    with open(args.out / "part1_fixed_faults.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(args.out / "part1_branches.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(branch_rows[0]))
        w.writeheader()
        w.writerows(branch_rows)
    ok = worst < 1e-9 and worst_z < 5
    log = [f"Part 1: {sum(r['applicable'] for r in rows)} fixed single-fault cases "
           f"({len(cases())} locations x X/Z x 2 versions, minus not-applicable rows)",
           f"Aer exact recomputation: max |model - Aer| = {worst:.1e} over {len(jobs)} values",
           f"Aer sampled asymmetric input ({args.shots} shots, mid-circuit measurement): largest |z| = {worst_z:.2f}",
           f"check {'passed' if ok else 'FAILED'} ({time.time() - t0:.0f}s)"]
    (args.out / "part1_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
