"""Cross-checks of circuit_model.py against the group's code and Qiskit Aer.

Run from the project root:

    python analysis/steane_faults/part_validation.py

Checks (all must pass; the script exits with status 1 otherwise):
  V1  Gate lists: the model's encoder, decoder, syndrome round and lookup table are the
      gates of Overleaf/steane_ct_teleportation.py (steane_encoder, extract_and_recover).
  V2  Pauli-frame propagation vs Aer, gate level. Three probe circuits built from the model's
      own gate lists, each started from reference Bell pairs:
        bob   one block b1: encode, Q, decode, discard and re-prepare, encode, Q, decode
        bell  blocks a1, b1: encode, transversal H and CNOT (resource Bell pair), Q on both, decode
        alice blocks q1, a1: encode, transversal CNOT and H (Bell-basis gates), Q on both, decode
      Every location x {X, Y, Z} and random sets of 2-4 faults. Aer (statevector, shots with
      mid-circuit measurement and classically controlled recovery) must return one outcome,
      equal bit for bit (all syndrome bits and the final reference-Bell checks) to the frame model.
  V3  Exact six-qubit evaluator vs Aer, with Alice's measurement deferred (controlled
      feedforward) and the probability read from the statevector: every unencoded location
      x {X, Y, Z}, random sets of 2-4 faults, and the four input states of Part 1.
      A second, shot-based Aer run with mid-circuit measurement and if_test feedforward is
      compared within 5 standard deviations.
  V4  The full Steane model reproduces all 240 trials and 6 cases of the six-stage Aer study
      (results/trials.csv, results/cases.csv), both arms.
  V5  The model agrees with the 44-qubit end-to-end Aer runs of the report design, with one
      and with two simultaneous faults (analysis/report_audit/outputs/e2e_44qubit_report_design_*run.txt):
      two-sided binomial test of the observed passes against the model's probability, p > 0.01.
  V6  The Haar average of the input-specific success probability equals (4 F_e + 1) / 5.
Outputs go to analysis/steane_faults/results/validation/.
"""
import argparse
import csv
import itertools
import random
import sys
import time
from math import comb, pi, sqrt
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import StatePreparation
from qiskit_aer import AerSimulator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "Overleaf"))

import circuit_model as cm  # noqa: E402
from steane_ct_teleportation import SYNDROMES as GROUP_SYNDROMES, extract_and_recover, steane_encoder  # noqa: E402

INPUTS = {
    "00": np.array([1, 0, 0, 0]),
    "++": np.array([1, 1, 1, 1]) / 2,
    "asym": np.array([1, 2j, -3, 1 - 1j]),          # the 44-qubit end-to-end input
    "ent": np.array([1, 0, 0, 1j]) / sqrt(2),       # ENTANGLED_INPUT of the group's script
}


# ------------------------------------------------------------------ V1
def _instr_list(qc):
    out = []
    for ins in qc.data:
        out.append((ins.operation.name, tuple(qc.find_bit(q).index for q in ins.qubits)))
    return out


def v1_structure(log):
    enc = steane_encoder()
    model = [(o[0].lower(), tuple(int(w.split(".d")[1]) for w in o[1:])) for o in cm._encoder("b1")]
    ok_enc = _instr_list(enc) == model
    model_dec = [(o[0].lower(), tuple(int(w.split(".d")[1]) for w in o[1:])) for o in cm._decoder("b1")]
    ok_dec = _instr_list(enc.inverse()) == model_dec

    data, anc = QuantumRegister(7, "d"), QuantumRegister(1, "p")
    sx, sz = ClassicalRegister(3, "sx"), ClassicalRegister(3, "sz")
    qc = QuantumCircuit(data, anc, sx, sz)
    extract_and_recover(qc, data, anc[0], sx, sz)
    group = []
    for ins in qc.data:
        name = ins.operation.name
        if name == "if_else":
            cond = ins.operation.condition
            body = ins.operation.blocks[0].data[0]
            group.append(("rec", cond[0].name, cond[1], body.operation.name, qc.find_bit(body.qubits[0]).index))
        elif name == "measure":
            reg, j = qc.find_bit(ins.clbits[0]).registers[0]
            group.append(("m", qc.find_bit(ins.qubits[0]).index, reg.name, j))
        else:
            group.append((name, tuple(qc.find_bit(q).index for q in ins.qubits)))
    idx = lambda w: 7 if w == "p1" else int(w.split(".d")[1])
    mine = []
    for o in cm._qround("b1"):
        if o[0] == "R":
            mine.append(("reset", (7,)))
        elif o[0] == "H":
            mine.append(("h", (idx(o[1]),)))
        elif o[0] == "CX":
            mine.append(("cx", (idx(o[1]), idx(o[2]))))
        elif o[0] == "M":
            mine.append(("m", 7, o[2][1], o[2][2]))
        elif o[0] == "REC":
            for p in range(7):
                mine.append(("rec", "sx", cm.SYNDROMES[p], "x", p))
                mine.append(("rec", "sz", cm.SYNDROMES[p], "z", p))
    ok_q = group == mine
    ok_s = tuple(cm.SYNDROMES) == tuple(GROUP_SYNDROMES)
    for name, ok in (("encoder = steane_encoder()", ok_enc), ("decoder = steane_encoder().inverse()", ok_dec),
                     ("syndrome round + lookup = extract_and_recover()", ok_q), ("lookup table = SYNDROMES", ok_s)):
        log(f"  V1 {name:<48} {'OK' if ok else 'MISMATCH'}")
    return all((ok_enc, ok_dec, ok_q, ok_s))


# ------------------------------------------------------------------ V2
def _probe_ops(kind):
    scratch = (0, 1, 2, 4, 5, 6)
    R = lambda b: [("R", f"{b}.d{k}") for k in scratch]
    if kind == "bob":
        refs = [("r1", "b1.d3")]
        body = (R("b1") + cm._encoder("b1") + cm._qround("b1") + cm._decoder("b1")
                + [("DISC", f"b1.d{k}") for k in scratch] + R("b1") + cm._encoder("b1") + cm._qround("b1")
                + cm._decoder("b1"))
        undo = []
    elif kind == "bell":
        refs = [("r1", "a1.d3"), ("r2", "b1.d3")]
        body = (R("a1") + R("b1") + cm._encoder("a1") + cm._encoder("b1")
                + [("H", f"a1.d{k}") for k in range(7)] + [("CX", f"a1.d{k}", f"b1.d{k}") for k in range(7)]
                + cm._qround("a1") + cm._qround("b1") + cm._decoder("a1") + cm._decoder("b1"))
        undo = [("CX", "a1.d3", "b1.d3"), ("H", "a1.d3")]
    else:
        refs = [("r1", "q1.d3"), ("r2", "a1.d3")]
        body = (R("q1") + R("a1") + cm._encoder("q1") + cm._encoder("a1")
                + [("CX", f"q1.d{k}", f"a1.d{k}") for k in range(7)] + [("H", f"q1.d{k}") for k in range(7)]
                + cm._qround("q1") + cm._qround("a1") + cm._decoder("q1") + cm._decoder("a1"))
        undo = [("H", "q1.d3"), ("CX", "q1.d3", "a1.d3")]
    pre = [o for r, d in refs for o in (("H", r), ("CX", r, d))]
    post = undo + [o for r, d in refs for o in (("CX", r, d), ("H", r))]
    finals = [w for r, d in refs for w in (d, r)]
    ops = pre + body + post
    first, last = len(pre), len(pre) + len(body) - 1
    return ops, (first, last), finals


def _op_locations(ops, span):
    locs = []
    for i in range(span[0], span[1] + 1):
        op = ops[i]
        if op[0] in ("R", "H"):
            locs.append((i, op[1]))
        elif op[0] == "CX":
            locs += [(i, op[1]), (i, op[2])]
        elif op[0] == "REC":
            locs += [(i, f"{op[1]}.d{k}") for k in range(7)]
    return locs


def _qiskit_from_ops(ops, finals, faults):
    names = set()
    for o in ops:
        if o[0] in ("R", "H", "DISC", "M"):
            names.add(o[1])
        elif o[0] == "CX":
            names.update(o[1:3])
        elif o[0] == "REC":
            names.update(f"{o[1]}.d{k}" for k in range(7))
    names = sorted(names)
    qreg = QuantumRegister(len(names), "q")
    Q = dict(zip(names, qreg))
    blocks = sorted({o[1] for o in ops if o[0] == "REC"})
    regs = {(b, k): ClassicalRegister(3, f"{k}_{b}") for b in blocks for k in ("sx", "sz")}
    out = ClassicalRegister(len(finals), "out")
    qc = QuantumCircuit(qreg, *regs.values(), out)
    by_idx = {}
    for i, w, p in faults:
        by_idx.setdefault(i, []).append((w, p))
    for i, op in enumerate(ops):
        t = op[0]
        if t in ("R", "DISC"):
            qc.reset(Q[op[1]])
        elif t == "H":
            qc.h(Q[op[1]])
        elif t == "CX":
            qc.cx(Q[op[1]], Q[op[2]])
        elif t == "M":
            blk, kind, j = op[2]
            qc.measure(Q[op[1]], regs[(blk, kind)][j])
        elif t == "REC":
            blk = op[1]
            for p in range(7):
                with qc.if_test((regs[(blk, "sx")], cm.SYNDROMES[p])):
                    qc.x(Q[f"{blk}.d{p}"])
                with qc.if_test((regs[(blk, "sz")], cm.SYNDROMES[p])):
                    qc.z(Q[f"{blk}.d{p}"])
        for w, p in by_idx.get(i, ()):
            getattr(qc, p.lower())(Q[w])
    for k, w in enumerate(finals):
        qc.measure(Q[w], out[k])
    return qc, regs, out


def _predict(ops, finals, faults):
    by_idx = {}
    for i, w, p in faults:
        by_idx.setdefault(i, []).append((w, p))
    r = cm.propagate(ops, by_idx)
    bits = {k: v for k, v in r["rec"].items()}
    final = tuple(r["frame"].get(w, [0, 0])[0] for w in finals)
    return bits, final


def v2_frames(sim, log, rows, seed, n_multi):
    rng = random.Random(seed)
    all_ok = True
    for kind in ("bob", "bell", "alice"):
        ops, span, finals = _probe_ops(kind)
        locs = _op_locations(ops, span)
        cases = [[(i, w, p)] for (i, w) in locs for p in "XYZ"]
        for _ in range(n_multi):
            k = rng.randint(2, 4)
            cases.append([(i, w, rng.choice("XYZ")) for (i, w) in rng.sample(locs, k)])
        cases.append([])
        t0 = time.time()
        circuits, meta = [], []
        for faults in cases:
            qc, regs, out = _qiskit_from_ops(ops, finals, faults)
            circuits.append(qc)
            meta.append((faults, regs, out, qc))
        ok_n = 0
        for start in range(0, len(circuits), 200):
            chunk = circuits[start:start + 200]
            res = sim.run(chunk, shots=2, seed_simulator=seed).result()
            for j in range(len(chunk)):
                faults, regs, out, qc = meta[start + j]
                counts = res.get_counts(j).int_outcomes()
                deterministic = len(counts) == 1
                word = next(iter(counts))
                bit = lambda clbit: (word >> qc.find_bit(clbit).index) & 1
                got_syn = {(b, kd, jj): bit(reg[jj]) for (b, kd), reg in regs.items() for jj in range(3)}
                got_fin = tuple(bit(out[jj]) for jj in range(len(finals)))
                pred_syn, pred_fin = _predict(ops, finals, faults)
                pred_syn_full = {key: pred_syn.get(key, 0) for key in got_syn}
                ok = deterministic and got_syn == pred_syn_full and got_fin == pred_fin
                ok_n += ok
                rows.append({"probe": kind, "n_faults": len(faults),
                             "faults": " ".join(f"{p}@{w}#{i}" for i, w, p in faults),
                             "aer_final": "".join(map(str, got_fin)), "model_final": "".join(map(str, pred_fin)),
                             "aer_syndromes": "".join(str(got_syn[k]) for k in sorted(got_syn)),
                             "model_syndromes": "".join(str(pred_syn_full[k]) for k in sorted(got_syn)),
                             "deterministic": deterministic, "match": ok})
        n_single = 3 * len(locs)
        log(f"  V2 probe {kind:<5}: {len(locs):>3} locations x XYZ = {n_single} single + {n_multi} multi + clean; "
            f"{ok_n}/{len(cases)} agree bit for bit ({time.time() - t0:.0f}s)")
        all_ok &= ok_n == len(cases)
    return all_ok


# ------------------------------------------------------------------ V3
def _gate(qc, op, wires, ctrl=None):
    """Apply a model op (bare layer) to a Qiskit circuit, optionally controlled on ctrl."""
    if op[0] == "CX":
        if ctrl is None:
            qc.cx(wires[op[1]], wires[op[2]])
        else:
            qc.ccx(ctrl, wires[op[1]], wires[op[2]])
        return
    if op[0] == "R":
        return
    G, w = op[1], wires[op[2]]
    if np.allclose(G, cm.H):
        assert ctrl is None
        qc.h(w)
    elif np.allclose(G, cm.X):
        qc.x(w) if ctrl is None else qc.cx(ctrl, w)
    else:
        assert np.allclose(G, np.diag(np.diag(G))) and abs(G[0, 0] - 1) < 1e-12
        theta = float(np.angle(G[1, 1]))
        qc.p(theta, w) if ctrl is None else qc.cp(theta, ctrl, w)


def _pauli(qc, w, p, ctrl=None):
    for letter in ("X", "Z"):
        if p == letter or p == "Y":
            if ctrl is None:
                getattr(qc, letter.lower())(w)
            else:
                (qc.cx if letter == "X" else qc.cz)(ctrl, w)


def bare_circuit(injections, *, psi=None, deferred=True):
    """Bare protocol in Qiskit with the model's gate list. psi=None: Choi test with two references."""
    names = ["q1", "a1", "q2", "a2", "b1", "b2"]
    qr = QuantumRegister(6, "w")
    W = dict(zip(names, qr))
    regs = [qr]
    if psi is None:
        ref = QuantumRegister(2, "ref")
        regs.append(ref)
    qc = QuantumCircuit(*regs)
    if not deferred:
        m = ClassicalRegister(4, "m")
        out = ClassicalRegister(2 if psi is not None else 4, "out")
        qc.add_register(m, out)
    if psi is None:
        qc.h(ref)
        qc.cx(ref[0], W["q1"])
        qc.cx(ref[1], W["q2"])
    else:
        prep = transpile(QuantumCircuit(2).compose(StatePreparation(np.asarray(psi) / np.linalg.norm(psi))),
                         basis_gates=["u", "cx"], optimization_level=0)
        qc.compose(prep, qubits=[W["q2"], W["q1"]], inplace=True)
    pre_inj, ff_inj = {}, {}
    for seg, idx, w, p in injections:
        (pre_inj if seg == "pre" else ff_inj).setdefault((seg, idx), []).append((w, p))
    for i, op in enumerate(cm.PRE):
        _gate(qc, op, W)
        for w, p in pre_inj.get(("pre", i), ()):
            _pauli(qc, W[w], p)
    bit_of = {"s1": "q1", "t1": "a1", "s2": "q2", "t2": "a2"}
    mbit = {"q1": 0, "a1": 1, "q2": 2, "a2": 3}
    if not deferred:
        for w, k in mbit.items():
            qc.measure(W[w], m[k])
    for name in ("t1", "t2", "s1", "s2"):
        ctrl_q = W[bit_of[name]]
        if deferred:
            for j, op in enumerate(cm.FF_BLOCKS[name]):
                _gate(qc, op, W, ctrl=ctrl_q)
                for w, p in ff_inj.get((name, j), ()):
                    _pauli(qc, W[w], p, ctrl=ctrl_q)
        else:
            with qc.if_test((m[mbit[bit_of[name]]], 1)):
                for j, op in enumerate(cm.FF_BLOCKS[name]):
                    _gate(qc, op, W)
                    for w, p in ff_inj.get((name, j), ()):
                        _pauli(qc, W[w], p)
    qc.cp(-pi / 4, W["b1"], W["b2"])
    if psi is None:
        qc.cx(ref[0], W["b1"])
        qc.cx(ref[1], W["b2"])
        qc.h(ref)
        targets = [ref[0], ref[1], W["b1"], W["b2"]]
    else:
        qc.compose(prep.inverse(), qubits=[W["b2"], W["b1"]], inplace=True)
        targets = [W["b1"], W["b2"]]
    if deferred:
        qc.save_probabilities(targets)
    else:
        qc.measure(targets, out)
    return qc


def _all_bare_injections():
    locs = cm.unencoded_locations()
    return [(l.block, l.index, l.wire) for l in locs]


def v3_bare(sim, log, rows, seed, n_multi, n_shot_cases, shots):
    rng = random.Random(seed + 1)
    slots = _all_bare_injections()
    cases = [[(s[0], s[1], s[2], p)] for s in slots for p in "XYZ"]
    for _ in range(n_multi):
        k = rng.randint(2, 4)
        cases.append([(s[0], s[1], s[2], rng.choice("XYZ")) for s in rng.sample(slots, k)])
    cases.append([])
    jobs = [(c, None) for c in cases]
    for name, psi in INPUTS.items():
        jobs += [(c, name) for c in cases[: 3 * len(slots)] + [[]]]
    t0 = time.time()
    circuits = [bare_circuit(c, psi=None if name is None else INPUTS[name]) for c, name in jobs]
    res = sim.run(transpile(circuits, sim, optimization_level=0), shots=1).result()
    worst, ok_n = 0.0, 0
    for j, (c, name) in enumerate(jobs):
        aer = float(res.data(j)["probabilities"][0])
        maps = cm.bare_eval(c)
        model = cm.entanglement_fidelity(maps) if name is None else cm.input_pass_probability(maps, INPUTS[name])
        diff = abs(aer - model)
        worst = max(worst, diff)
        ok_n += diff < 1e-9
        rows.append({"test": "deferred-exact", "input": name or "choi", "faults": " ".join(f"{p}@{w}#{s}{i}" for s, i, w, p in c),
                     "aer": f"{aer:.12f}", "model": f"{model:.12f}", "shots": "", "match": diff < 1e-9})
    log(f"  V3 deferred measurement, exact: {ok_n}/{len(jobs)} agree (max |diff| = {worst:.1e}; "
        f"{len(slots)} locations x XYZ, {n_multi} multi-fault sets, 4 inputs + Choi) ({time.time() - t0:.0f}s)")
    exact_ok = ok_n == len(jobs)

    # shot-based run with mid-circuit measurement and classical feedforward
    sub = rng.sample([j for j in jobs if j[0]], n_shot_cases) + [([], None), ([], "asym")]
    circuits = [bare_circuit(c, psi=None if name is None else INPUTS[name], deferred=False) for c, name in sub]
    res = sim.run(transpile(circuits, sim, optimization_level=0), shots=shots, seed_simulator=seed).result()
    ok_s, worst_z = 0, 0.0
    for j, (c, name) in enumerate(sub):
        counts = res.get_counts(j).int_outcomes()
        qc = circuits[j]
        out_reg = [r for r in qc.cregs if r.name == "out"][0]
        offs = [qc.find_bit(b).index for b in out_reg]
        passed = sum(v for key, v in counts.items() if all(((key >> o) & 1) == 0 for o in offs))
        maps = cm.bare_eval(c)
        model = cm.entanglement_fidelity(maps) if name is None else cm.input_pass_probability(maps, INPUTS[name])
        freq = passed / shots
        sigma = max(sqrt(model * (1 - model) / shots), 0.5 / shots)
        z = abs(freq - model) / sigma
        worst_z = max(worst_z, z)
        ok_s += z < 5
        rows.append({"test": "mid-circuit-shots", "input": name or "choi", "faults": " ".join(f"{p}@{w}#{s}{i}" for s, i, w, p in c),
                     "aer": f"{freq:.6f}", "model": f"{model:.12f}", "shots": shots, "match": z < 5})
    log(f"  V3 mid-circuit measurement, {shots} shots: {ok_s}/{len(sub)} within 5 sigma (largest |z| = {worst_z:.2f})")
    return exact_ok and ok_s == len(sub)


# ------------------------------------------------------------------ V4
def stage_location(stage, wire, position, version):
    """Model location of a six-stage study fault (wire: block name, position: data index or None)."""
    if version == "unencoded":
        if stage == "pre_ct":
            return ("pre", 6 if wire == "b1" else 7, wire)
        if stage in ("bare_ct_out", "encoded_wait", "alice_before_Q", "bob_after_decode"):
            return ("pre", 12, wire)
        if stage in ("alice_readout", "alice_after_bell"):
            return ("pre", cm.IDX_LAST, wire)
    if stage == "alice_after_bell":
        return cm.find("steane", "E Alice Bell gates", f"{wire}.d{position}")
    seg_of = {"pre_ct": "B Bell pairs", "encoded_wait": "D CT window", "alice_readout": "G Alice decode and readout",
              "bob_after_decode": "I Bob decode"}
    if stage == "bare_ct_out":
        return next(l for l in cm.steane_locations() if l.kind == "bare" and l.index == 12 and l.wire == wire)
    if stage == "alice_before_Q":
        qubit = f"{wire}.d{position}"
        hits = [l for l in cm.steane_locations() if l.kind == "frame" and l.wire == qubit and l.index < cm.STEANE_SEG.index("E Alice Bell gates")]
        return hits[-1]
    qubit = f"{wire}.d{3 if position is None else position}"
    return cm.find("steane", seg_of[stage], qubit, kind="frame")


def _eval_stage_faults(version, faults):
    """faults: list of (stage, wire, position, pauli)."""
    if version == "unencoded":
        return cm.entanglement_fidelity(cm.bare_eval([stage_location(s, w, None, version) + (p,) for s, w, _, p in faults]))
    return cm.fe([(stage_location(s, w, pos, version), p) for s, w, pos, p in faults])


def v4_six_stage(log, rows):
    ok_n, n = 0, 0
    with open(HERE / "results" / "trials.csv") as f:
        trials = list(csv.DictReader(f))
    for t in trials:
        pos = None if t["position"] in ("", "None") else int(t["position"])
        for arm in ("unencoded", "steane"):
            aer = int(t[f"{arm}_pass"]) / int(t[f"{arm}_shots"])
            model = _eval_stage_faults(arm, [(t["stage"], t["wire"], pos, t["pauli"])])
            ok = abs(aer - model) < 1e-9
            ok_n += ok
            n += 1
            rows.append({"source": "trials.csv", "id": t["trial_id"], "arm": arm, "stage": t["stage"],
                         "fault": f"{t['pauli']}@{t['wire']}" + ("" if pos is None else f".d{pos}"),
                         "aer": f"{aer:.4f}", "model": f"{model:.4f}", "match": ok})
    with open(HERE / "results" / "cases.csv") as f:
        cases = list(csv.DictReader(f))
    matched_cases = 0
    for c in cases:
        faults = []
        if c["faults"] != "none":
            for item in c["faults"].split(";"):
                parts = item.strip().split(":")
                pos = int(parts[2][1:]) if len(parts) == 4 else None
                faults.append((parts[0], parts[1], pos, parts[-1]))
        for arm in ("unencoded", "steane"):
            if not c.get(f"{arm}_pass"):
                continue
            aer = int(c[f"{arm}_pass"]) / int(c[f"{arm}_shots"])
            model = 1.0 if not faults else _eval_stage_faults(arm, faults)
            ok = abs(aer - model) < 1e-9
            ok_n += ok
            n += 1
            matched_cases += 1
            rows.append({"source": "cases.csv", "id": c["case"], "arm": arm, "stage": "",
                         "fault": c["faults"], "aer": f"{aer:.4f}", "model": f"{model:.4f}", "match": ok})
    log(f"  V4 six-stage Aer study: {ok_n}/{n} agree ({len(trials)} trials x 2 arms, {matched_cases} case rows)")
    return ok_n == n and matched_cases > 0


# ------------------------------------------------------------------ V5
def v5_e2e(log, rows):
    out = ROOT / "analysis" / "report_audit" / "outputs"
    files = [out / "e2e_44qubit_report_design_run.txt", out / "e2e_44qubit_report_design_multifault_run.txt"]
    psi = INPUTS["asym"]
    wait = lambda q: cm.find("steane", "D CT window", q, kind="frame")
    loc = {
        0: [],
        4: [(cm.find("steane", "A prepare", "q1.d6"), "Z")],
        5: [(cm.find("steane", "E Alice Bell gates", "a1.d0"), "X")],
        6: [(cm.find("steane", "F Alice recovery", "a1.d0"), "X")],
        7: [(cm.find("steane", "F Alice recovery", "a1.d2"), "X")],
        9: [(wait("b1.d0"), "X"), (wait("b1.d1"), "X")],
        10: [(wait("b1.d0"), "X"), (wait("b2.d1"), "X")],
        11: [(wait("b1.d0"), "X"), (cm.find("steane", "A prepare", "q1.d6"), "Z")],
    }
    ok_all, n = True, 0
    for path in files:
        if not path.exists():
            log(f"  V5 missing {path.name}")
            ok_all = False
            continue
        for line in path.read_text().splitlines():
            parts = line.split()
            if not parts or not parts[0].isdigit() or "returned" not in line:
                continue
            case = int(parts[0])
            got, shots = map(int, line.split("returned")[1].split()[0].split("/"))
            model = cm.input_pass_probability(cm.evaluate(loc[case])[0], psi)
            # two-sided binomial test: total probability of counts no more likely than the observed one
            pmf = [comb(shots, k) * model ** k * (1 - model) ** (shots - k) for k in range(shots + 1)]
            p_obs = sum(v for v in pmf if v <= pmf[got] + 1e-15)
            ok = p_obs > 0.01
            ok_all &= ok
            n += 1
            rows.append({"file": path.name, "case": case, "label": line.split("returned")[0][len(parts[0]):].strip(),
                         "aer": f"{got}/{shots}", "model_probability": f"{model:.6f}",
                         "binomial_p_value": f"{p_obs:.3f}", "consistent": ok})
            log(f"  V5 e2e case {case:>2}: Aer {got}/{shots}, model P(asym) = {model:.4f}, binomial p = {p_obs:.3f}")
    return ok_all and n >= 5


# ------------------------------------------------------------------ V6
def v6_haar(log, seed):
    rng = np.random.default_rng(seed)
    configs = [[], [(cm.find("steane", "F Alice recovery", "a1.d0"), "X")],
               [(cm.find("unencoded", "J feedforward", "b1", op_prefix="[t1] X"), "Z")],
               [(cm.find("unencoded", "D CT window", "b2", last=False), "X")]]
    n = 20000
    psis = rng.normal(size=(n, 4)) + 1j * rng.normal(size=(n, 4))
    ok = True
    for c in configs:
        maps, _ = cm.evaluate(c)
        F = cm.entanglement_fidelity(maps)
        vals = np.array([cm.input_pass_probability(maps, p) for p in psis])
        se = vals.std() / sqrt(n)
        target = (4 * F + 1) / 5
        good = abs(vals.mean() - target) < 5 * se + 1e-12
        ok &= good
        name = "clean" if not c else f"{c[0][1]}@{c[0][0].wire} ({c[0][0].segment})"
        log(f"  V6 {name:<40} Haar mean {vals.mean():.4f} +- {se:.4f} vs (4F_e+1)/5 = {target:.4f}  {'OK' if good else 'MISMATCH'}")
    return ok


def _write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "validation")
    ap.add_argument("--seed", type=int, default=191)
    ap.add_argument("--multi", type=int, default=200, help="random multi-fault sets per probe")
    ap.add_argument("--shots", type=int, default=4000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    sim = AerSimulator(method="statevector")
    log("Validation of circuit_model.py")
    r2, r3, r4, r5 = [], [], [], []
    results = {
        "V1": v1_structure(log),
        "V2": v2_frames(sim, log, r2, args.seed, args.multi),
        "V3": v3_bare(sim, log, r3, args.seed, args.multi, 40, args.shots),
        "V4": v4_six_stage(log, r4),
        "V5": v5_e2e(log, r5),
        "V6": v6_haar(log, args.seed),
    }
    _write(args.out / "v2_frame_probes.csv", r2)
    _write(args.out / "v3_bare_evaluator.csv", r3)
    _write(args.out / "v4_six_stage_study.csv", r4)
    _write(args.out / "v5_e2e_44qubit.csv", r5)
    log("Summary: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in results.items())
        + f"  ({time.time() - t0:.0f}s)")
    (args.out / "validation_log.txt").write_text("\n".join(lines) + "\n")
    raise SystemExit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
