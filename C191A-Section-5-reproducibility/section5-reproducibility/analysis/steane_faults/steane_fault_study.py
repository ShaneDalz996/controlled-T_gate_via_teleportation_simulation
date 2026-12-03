"""Paired single- and double-fault study for the Steane-protected CT teleportation
circuit in Section 5 of the report (Fig. "Controlled-T teleportation with Steane
recovery").

Run from the project root (the folder that contains Overleaf/ and analysis/):

    python analysis/steane_faults/steane_fault_study.py

Circuit modeled (report Sec. 5.3):
  * Bob: encode, transversal CNOT from Alice's resource block, recovery Q,
    decode, physical CT on the two d3 qubits, re-encode, encoded storage while
    waiting for m, recovery Q, decode, physical feedforward C_m.
  * Alice: encoded input blocks q1, q2 and resource blocks a1, a2; transversal
    CNOT q -> a and transversal H on q; recovery Q on all four blocks; decode;
    measure d3.

Method (unchanged from Overleaf/steane_ct_fault_comparison.py, extended to the
report's Alice ordering):
  1. A physical probe determines the residual logical action of a fault:
       - Bob's stages use the 9-qubit single-block probe from the existing script
         (encode, fault, syndrome extraction and recovery, decode).
       - Alice's stage `alice_before_Q` ("before the Bell-basis gates") uses a
         17-qubit two-block probe: both blocks are encoded, the fault is injected,
         the transversal CNOT and H act, both blocks get one recovery round and
         are decoded. The residual is reported as a two-qubit Pauli acting before
         the logical Bell gates.
  2. The residual (Steane arm) or the raw Pauli (unencoded arm) is applied at the
     matching point of the 8-qubit teleportation test with two reference Bell
     pairs. The test undoes the ideal CT and the reference preparations; a shot
     passes if it returns 0000.
Every other gate and measurement is ideal. Each run injects at most two faults.

Outputs (CSV and text) go to analysis/steane_faults/results/ by default. At the end the
script calls summarize.py, which rebuilds every table, the figure and the report snippets
from the saved CSV files; summarize.py can also be run on its own.
"""

import argparse
import csv
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "Overleaf"))

from math import pi  # noqa: E402

import numpy  # noqa: E402
import qiskit  # noqa: E402
import qiskit_aer  # noqa: E402
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

from steane_ct_teleportation import (  # noqa: E402
    LOGICAL_INPUT,
    SYNDROMES,
    extract_and_recover,
    steane_encoder,
)
from steane_ct_fault_comparison import BELL_OUTCOME_PAULI, apply_pauli, block_probe  # noqa: E402

# ----------------------------------------------------------------------------
# Stage registry (proposal Sec. 1, with the report's Alice ordering)
# ----------------------------------------------------------------------------
STAGES = {
    # stage: (wires, fault sits inside an encoded block?, description)
    "pre_ct": (("b1", "b2"), True, "Bob's encoded resource block, before the recovery that precedes the physical CT"),
    "bare_ct_out": (("b1", "b2"), False, "Bob's decoded d3, after the physical CT and before re-encoding"),
    "encoded_wait": (("b1", "b2"), True, "Bob's encoded block while waiting for m, before his final recovery"),
    "alice_before_Q": (("q1", "a1", "q2", "a2"), True, "Alice's encoded block before the Bell-basis gates (recovery follows the gates)"),
    "alice_readout": (("q1", "a1", "q2", "a2"), False, "Alice's decoded d3, just before the Z-basis readout"),
    "bob_after_decode": (("b1", "b2"), False, "Bob's decoded d3, after decoding and before feedforward"),
}
PROTECTED = ("pre_ct", "encoded_wait", "alice_before_Q")
PAIR = {"q1": ("q1", "a1"), "a1": ("q1", "a1"), "q2": ("q2", "a2"), "a2": ("q2", "a2")}


def predicted_pass(stage, pauli, arm):
    """Expected all-pass outcome under ideal recovery (used only as a check)."""
    harmless_readout_z = stage == "alice_readout" and pauli == "Z"
    if arm == "unencoded":
        return harmless_readout_z
    return harmless_readout_z or stage in PROTECTED


# ----------------------------------------------------------------------------
# Sampling (proposal Sec. 2B)
# ----------------------------------------------------------------------------
def sample_trials(seed, per_stage):
    """Per stage: per_stage/2 X and per_stage/2 Z in shuffled order; positions drawn
    uniformly with replacement from the registered candidates."""
    if per_stage % 2:
        raise ValueError("per_stage must be even (equal X and Z)")
    rng = random.Random(seed)
    trials = []
    for stage, (wires, encoded, _) in STAGES.items():
        paulis = ["X"] * (per_stage // 2) + ["Z"] * (per_stage // 2)
        rng.shuffle(paulis)
        candidates = [(w, p) for w in wires for p in (range(7) if encoded else (None,))]
        for k, pauli in enumerate(paulis):
            wire, position = rng.choice(candidates)
            trials.append({
                "trial_id": len(trials), "stage": stage, "order_in_stage": k,
                "wire": wire, "position": position, "pauli": pauli,
            })
    return trials


# ----------------------------------------------------------------------------
# Physical probes
# ----------------------------------------------------------------------------
def bell_pair_probe(fault_block, position, pauli, *, after_bell_gates=False):
    """Two-block probe for Alice's q_i and a_i blocks in the report's ordering.

    fault_block is "q" or "a". Returns a circuit whose measured word holds
    sx_q, sz_q, sx_a, sz_a (3 bits each) and out (4 bits): out0 = X part on q,
    out1 = Z part on q, out2 = X part on a, out3 = Z part on a, all for the
    residual Pauli R defined by actual = (logical Bell gates) * R.
    """
    qd, ad = QuantumRegister(7, "q"), QuantumRegister(7, "a")
    rq, ra, anc = QuantumRegister(1, "rq"), QuantumRegister(1, "ra"), QuantumRegister(1, "anc")
    sxq, szq, sxa, sza = (ClassicalRegister(3, n) for n in ("sxq", "szq", "sxa", "sza"))
    out = ClassicalRegister(4, "out")
    qc = QuantumCircuit(qd, ad, rq, ra, anc, sxq, szq, sxa, sza, out)
    enc = steane_encoder()
    qin, ain = qd[LOGICAL_INPUT], ad[LOGICAL_INPUT]
    for ref, inp in ((rq[0], qin), (ra[0], ain)):
        qc.h(ref)
        qc.cx(ref, inp)
    qc.compose(enc, qubits=qd, inplace=True)
    qc.compose(enc, qubits=ad, inplace=True)
    target = qd if fault_block == "q" else ad
    if not after_bell_gates:
        apply_pauli(qc, target[position], pauli)
    for k in range(7):                       # transversal Bell-basis gates
        qc.cx(qd[k], ad[k])
    for k in range(7):
        qc.h(qd[k])
    if after_bell_gates:
        apply_pauli(qc, target[position], pauli)
    extract_and_recover(qc, qd, anc[0], sxq, szq)
    extract_and_recover(qc, ad, anc[0], sxa, sza)
    qc.compose(enc.inverse(), qubits=qd, inplace=True)
    qc.compose(enc.inverse(), qubits=ad, inplace=True)
    qc.h(qin)                                # undo the ideal logical Bell gates
    qc.cx(qin, ain)
    for ref, inp in ((rq[0], qin), (ra[0], ain)):
        qc.cx(ref, inp)
        qc.h(ref)
    qc.measure([qin, rq[0], ain, ra[0]], out)
    return qc


def _deterministic(counts, shots, label):
    if len(counts) != 1 or sum(counts.values()) != shots:
        raise AssertionError(f"non-deterministic probe {label}: {counts}")
    return next(iter(counts))


def run_probes(sim, keys, shots, seed):
    """keys: tuples identifying unique probes. Returns {key: result dict}."""
    circuits = []
    for key in keys:
        kind = key[0]
        if kind == "block":                  # ("block", ((pauli, pos), ...), bare_fault)
            circuits.append(block_probe(key[1], bare_fault=key[2]))
        else:                                # ("pair", block, pos, pauli, after_bell)
            circuits.append(bell_pair_probe(key[1], key[2], key[3], after_bell_gates=key[4]))
    compiled = transpile(circuits, sim, optimization_level=0, num_processes=1)
    result = sim.run(compiled, shots=shots, seed_simulator=seed).result()
    out = {}
    for i, key in enumerate(keys):
        word = _deterministic(result.get_counts(i).int_outcomes(), shots, key)
        nbits = 8 if key[0] == "block" else 16
        raw = format(word, f"0{nbits}b")
        if key[0] == "block":
            out[key] = {"sx": word & 7, "sz": (word >> 3) & 7, "residual": BELL_OUTCOME_PAULI[word >> 6],
                        "syndrome": f"{word & 7:03b}/{(word >> 3) & 7:03b}", "raw": raw}
        else:
            o = word >> 12
            rq_ = BELL_OUTCOME_PAULI[(o & 1) | (((o >> 1) & 1) << 1)]
            ra_ = BELL_OUTCOME_PAULI[((o >> 2) & 1) | (((o >> 3) & 1) << 1)]
            out[key] = {"sx_q": word & 7, "sz_q": (word >> 3) & 7, "sx_a": (word >> 6) & 7, "sz_a": (word >> 9) & 7,
                        "residual_q": rq_, "residual_a": ra_,
                        "syndrome": f"q {word & 7:03b}/{(word >> 3) & 7:03b}; a {(word >> 6) & 7:03b}/{(word >> 9) & 7:03b}",
                        "raw": raw}
    return out


# ----------------------------------------------------------------------------
# Teleportation test with two reference Bell pairs (same gate order as the
# existing build_choi_test, but accepting several injections)
# ----------------------------------------------------------------------------
def choi_test(injections=()):
    """injections: iterable of (stage, wire, pauli)."""
    q, a, b = (QuantumRegister(2, n) for n in ("q", "a", "b"))
    ref = QuantumRegister(2, "ref")
    m, out = ClassicalRegister(4, "m"), ClassicalRegister(4, "out")
    qc = QuantumCircuit(q, a, b, ref, m, out)
    wires = {"q1": q[0], "q2": q[1], "a1": a[0], "a2": a[1], "b1": b[0], "b2": b[1]}
    injections = list(injections)

    def inject(stage, only=None):
        for s, w, p in injections:
            if s == stage and (only is None or w in only):
                apply_pauli(qc, wires[w], p)

    qc.h(ref)
    qc.cx(ref, q)
    qc.h(a)
    qc.cx(a, b)
    inject("pre_ct")
    qc.cp(pi / 4, b[0], b[1])
    inject("bare_ct_out")
    inject("encoded_wait")
    inject("alice_before_Q")
    for i in range(2):
        qc.cx(q[i], a[i])
        qc.h(q[i])
        inject("alice_readout", only=(f"q{i+1}", f"a{i+1}"))
        qc.measure(q[i], m[2 * i])
        qc.measure(a[i], m[2 * i + 1])
    inject("bob_after_decode")
    for i in range(2):
        with qc.if_test((m[2 * i + 1], 1)):
            qc.x(b[i])
            qc.cp(pi / 2, b[0], b[1])
            qc.tdg(b[1 - i])
    for i in range(2):
        with qc.if_test((m[2 * i], 1)):
            qc.z(b[i])
    qc.cp(-pi / 4, b[0], b[1])
    qc.cx(ref, b)
    qc.h(ref)
    qc.measure([ref[0], b[0], ref[1], b[1]], out)
    return qc


def run_tests(sim, circuits, shots, seed):
    compiled = transpile(circuits, sim, optimization_level=0, num_processes=1)
    result = sim.run(compiled, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(result.status)
    rows = []
    for i in range(len(circuits)):
        counts = result.get_counts(i).int_outcomes()
        branch = [0] * 16
        passed = 0
        for key, c in counts.items():
            branch[key & 15] += c
            if key >> 4 == 0:
                passed += c
        rows.append({"pass": passed, "shots": sum(counts.values()), "branches_seen": sum(1 for v in branch if v),
                     "branch_counts": ";".join(map(str, branch)), "raw": counts})
    return rows


# ----------------------------------------------------------------------------
# Mapping a fault to probe keys and Steane-arm injections
# ----------------------------------------------------------------------------
def probe_key(stage, wire, position, pauli):
    if stage in ("pre_ct", "encoded_wait"):
        return ("block", ((pauli, position),), "I")
    if stage == "bare_ct_out":
        return ("block", (), pauli)
    if stage == "alice_before_Q":
        return ("pair", wire[0], position, pauli, False)
    return None


def steane_injections(stage, wire, pauli, probe):
    if probe is None:                         # decoded wire: same raw Pauli as unencoded
        return [(stage, wire, pauli)], "-", pauli
    if "residual" in probe:
        return [(stage, wire, probe["residual"])], probe["syndrome"], probe["residual"]
    qw, aw = PAIR[wire]
    inj = [(stage, qw, probe["residual_q"]), (stage, aw, probe["residual_a"])]
    return inj, probe["syndrome"], f"{qw}:{probe['residual_q']} {aw}:{probe['residual_a']}"


# ----------------------------------------------------------------------------
def _matplotlib_version():
    try:
        import matplotlib
        return matplotlib.__version__
    except ImportError:
        return "not installed (needed only by summarize.py)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=191, help="sampling seed and Aer seed (default 191)")
    ap.add_argument("--per-stage", type=int, default=40, help="paired trials per stage, half X and half Z (default 40)")
    ap.add_argument("--shots", type=int, default=256, help="shots per arm per test circuit (default 256)")
    ap.add_argument("--probe-shots", type=int, default=8, help="shots per physical probe; all must agree (default 8)")
    ap.add_argument("--out", type=Path, default=HERE / "results", help="output directory")
    ap.add_argument("--no-summary", action="store_true", help="skip summarize.py after the run")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = []

    def say(msg=""):
        print(msg, flush=True)
        log.append(msg)

    sim = AerSimulator(method="statevector", max_parallel_threads=4, shot_branching_enable=True)
    env = {"python": platform.python_version(), "qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
           "numpy": numpy.__version__, "matplotlib": _matplotlib_version(), "platform": platform.platform()}
    say(f"Steane fault study  {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    say("command: python " + " ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:]))
    say("environment: " + json.dumps(env))
    say(f"seed={args.seed} per_stage={args.per_stage} shots={args.shots} probe_shots={args.probe_shots}")

    trials = sample_trials(args.seed, args.per_stage)

    # fixed and double-fault cases (proposal Sec. 2A and 2C) plus the report's separate test
    cases = [
        {"case": "clean baseline", "faults": []},
        {"case": "fixed: X in Bob's encoded storage", "faults": [("encoded_wait", "b1", 6, "X")],
         "history": "111/000, I; unencoded 0/256, Steane 256/256"},
        {"case": "fixed: X after physical CT, before re-encoding", "faults": [("bare_ct_out", "b1", None, "X")],
         "history": "000/000, X; unencoded 0/256, Steane 0/256"},
        {"case": "fixed: Z just before Alice's Z readout", "faults": [("alice_readout", "q2", None, "Z")],
         "history": "-, Z; unencoded 256/256, Steane 256/256"},
        {"case": "double X, same block (b1:d0 + b1:d1)", "faults": [("encoded_wait", "b1", 0, "X"), ("encoded_wait", "b1", 1, "X")],
         "history": "011/000, X; Steane 0/256"},
        {"case": "double X, different blocks (b1:d0 + b2:d1)", "faults": [("encoded_wait", "b1", 0, "X"), ("encoded_wait", "b2", 1, "X")]},
        {"case": "report check: X on q1 d3 after Bell-basis gates, before Q", "faults": [("alice_after_bell", "q1", 3, "X")],
         "history": "report Sec. 5.4: unencoded 0/256, Steane 256/256"},
    ]

    # unique probes
    keys = []
    for t in trials:
        k = probe_key(t["stage"], t["wire"], t["position"], t["pauli"])
        if k:
            keys.append(k)
    keys += [("block", (("X", 6),), "I"), ("block", (), "X"), ("block", (("X", 0), ("X", 1)), "I"),
             ("block", (("X", 0),), "I"), ("block", (("X", 1),), "I"), ("pair", "q", 3, "X", True)]
    keys = list(dict.fromkeys(keys))
    tp = time.time()
    probes = run_probes(sim, keys, args.probe_shots, args.seed)
    say(f"probes: {len(keys)} unique configurations, {args.probe_shots} shots each, all deterministic "
        f"({time.time() - tp:.1f}s)")

    # build all test circuits: cases first, then trial pairs
    circuits, meta = [], []
    for c in cases:
        f = c["faults"]
        if c["case"].startswith("clean"):
            circuits += [choi_test(), choi_test()]
            c["syndrome"], c["residual"] = "-", "I"
        elif c["case"].startswith("double X, same"):
            pr = probes[("block", (("X", 0), ("X", 1)), "I")]
            circuits += [choi_test([("encoded_wait", "b1", "X"), ("encoded_wait", "b1", "X")]),
                         choi_test([("encoded_wait", "b1", pr["residual"])])]
            c["syndrome"], c["residual"] = pr["syndrome"], pr["residual"]
            c["unencoded_note"] = "both X act on the single bare b1 qubit and cancel"
        elif c["case"].startswith("double X, different"):
            p1, p2 = probes[("block", (("X", 0),), "I")], probes[("block", (("X", 1),), "I")]
            circuits += [choi_test([("encoded_wait", "b1", "X"), ("encoded_wait", "b2", "X")]),
                         choi_test([("encoded_wait", "b1", p1["residual"]), ("encoded_wait", "b2", p2["residual"])])]
            c["syndrome"] = f"b1 {p1['syndrome']}; b2 {p2['syndrome']}"
            c["residual"] = f"b1:{p1['residual']} b2:{p2['residual']}"
        elif c["case"].startswith("report check"):
            pr = probes[("pair", "q", 3, "X", True)]
            circuits += [choi_test([("alice_readout", "q1", "X")]),      # bare: after H, before readout
                         choi_test([("alice_before_Q", "q1", pr["residual_q"]), ("alice_before_Q", "a1", pr["residual_a"])])]
            c["syndrome"], c["residual"] = pr["syndrome"], f"q1:{pr['residual_q']} a1:{pr['residual_a']}"
        else:
            stage, wire, pos, pauli = f[0]
            pr = probes.get(probe_key(stage, wire, pos, pauli)) if probe_key(stage, wire, pos, pauli) else None
            inj, syn, res = steane_injections(stage, wire, pauli, pr)
            circuits += [choi_test([(stage, wire, pauli)]), choi_test(inj)]
            c["syndrome"], c["residual"] = syn, res
        meta.append(("case", c))
    for t in trials:
        k = probe_key(t["stage"], t["wire"], t["position"], t["pauli"])
        inj, syn, res = steane_injections(t["stage"], t["wire"], t["pauli"], probes.get(k) if k else None)
        t["steane_syndrome"], t["steane_residual"] = syn, res
        circuits += [choi_test([(t["stage"], t["wire"], t["pauli"])]), choi_test(inj)]
        meta.append(("trial", t))

    tr = time.time()
    rows = run_tests(sim, circuits, args.shots, args.seed)
    say(f"teleportation tests: {len(circuits)} circuits x {args.shots} shots ({time.time() - tr:.1f}s)")

    for i, (kind, obj) in enumerate(meta):
        u, s = rows[2 * i], rows[2 * i + 1]
        for arm, r in (("unencoded", u), ("steane", s)):
            obj[f"{arm}_pass"], obj[f"{arm}_shots"] = r["pass"], r["shots"]
            obj[f"{arm}_branches_seen"], obj[f"{arm}_branch_counts"] = r["branches_seen"], r["branch_counts"]
        if kind == "trial":
            for arm in ("unencoded", "steane"):
                exp = predicted_pass(obj["stage"], obj["pauli"], arm)
                obj[f"{arm}_predicted"] = "pass" if exp else "fail"
                got = obj[f"{arm}_pass"]
                obj[f"{arm}_matches_prediction"] = (got == args.shots) if exp else (got < args.shots)

    # ------------------------------------------------------------------ files
    tcols = ["trial_id", "stage", "order_in_stage", "wire", "position", "pauli", "steane_syndrome", "steane_residual",
             "unencoded_pass", "unencoded_shots", "steane_pass", "steane_shots",
             "unencoded_predicted", "steane_predicted", "unencoded_matches_prediction", "steane_matches_prediction",
             "unencoded_branches_seen", "steane_branches_seen", "unencoded_branch_counts", "steane_branch_counts"]
    with open(args.out / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=tcols)
        w.writeheader()
        for t in trials:
            w.writerow({k: ("" if t.get(k) is None else t.get(k)) for k in tcols})
    ccols = ["case", "faults", "syndrome", "residual", "unencoded_pass", "unencoded_shots", "steane_pass", "steane_shots",
             "unencoded_branches_seen", "steane_branches_seen", "history", "unencoded_note"]
    with open(args.out / "cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ccols)
        w.writeheader()
        for _, c in [m for m in meta if m[0] == "case"]:
            row = {k: c.get(k, "") for k in ccols}
            row["faults"] = "; ".join(f"{s}:{wi}" + (f":d{p}" if p is not None else "") + f":{pa}" for s, wi, p, pa in c["faults"]) or "none"
            w.writerow(row)
    # raw Aer counts of every teleportation-test run, long format
    with open(args.out / "raw_counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_type", "run_id", "arm", "bell_outcome_s1t1s2t2", "check_bits", "count"])
        for i, (kind, obj) in enumerate(meta):
            rid = obj["trial_id"] if kind == "trial" else obj["case"]
            for arm, r in (("unencoded", rows[2 * i]), ("steane", rows[2 * i + 1])):
                for key in sorted(r["raw"]):
                    m_bits = "".join(str((key >> j) & 1) for j in range(4))        # m[0..3] = s1 t1 s2 t2
                    out_bits = "".join(str((key >> (4 + j)) & 1) for j in range(4))  # ref1, b1, ref2, b2
                    w.writerow([kind, rid, arm, m_bits, out_bits, r["raw"][key]])
    with open(args.out / "probes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["probe", "kind", "faults", "syndrome", "residual", "probe_shots", "raw_outcome"])
        for i, k in enumerate(keys):
            r = probes[k]
            if k[0] == "block":
                desc = ("bare d3 " + k[2]) if not k[1] else " + ".join(f"{p}@d{s}" for p, s in k[1])
                w.writerow([i, "single block", desc, r["syndrome"], r["residual"], args.probe_shots, r["raw"]])
            else:
                desc = f"{k[3]}@{k[1]}.d{k[2]} " + ("after Bell-basis gates" if k[4] else "before Bell-basis gates")
                w.writerow([i, "q/a block pair", desc, r["syndrome"], f"q:{r['residual_q']} a:{r['residual_a']}", args.probe_shots,
                            r["raw"]])
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")

    # ------------------------------------------------------------------ checks
    n = len(trials)
    clean = meta[0][1]
    checks = {
        "clean baseline 256/256 in both arms, 16 branches": clean["unencoded_pass"] == args.shots == clean["steane_pass"]
        and clean["unencoded_branches_seen"] == clean["steane_branches_seen"] == 16,
        "one unencoded and one Steane run per trial": len(rows) == 2 * len(meta) and n == len(STAGES) * args.per_stage,
        "every run has exactly the requested shots": all(r["shots"] == args.shots for r in rows)
        and all(sum(map(int, r["branch_counts"].split(";"))) == args.shots for r in rows),
        "X/Z balanced in every stage": all(sum(t["pauli"] == "X" for t in trials if t["stage"] == s) == args.per_stage // 2
                                           for s in STAGES),
        "every trial run is all-pass or all-fail": all(t[f"{a}_pass"] in (0, args.shots) for t in trials for a in ("unencoded", "steane")),
        "every trial matches the ideal-recovery prediction": all(t["unencoded_matches_prediction"] and t["steane_matches_prediction"] for t in trials),
        "all 16 Bell branches seen in every run": min(r["branches_seen"] for r in rows) == 16,
    }
    hist = {c["case"]: c for _, c in meta if _ == "case"}
    hc = lambda name: hist[name]
    checks["history: encoded-storage X@d6 -> 111/000, I, 0 vs 256"] = (
        hc("fixed: X in Bob's encoded storage")["syndrome"] == "111/000" and hc("fixed: X in Bob's encoded storage")["residual"] == "I"
        and hc("fixed: X in Bob's encoded storage")["unencoded_pass"] == 0 and hc("fixed: X in Bob's encoded storage")["steane_pass"] == args.shots)
    checks["history: X after physical CT -> 000/000, X, 0 vs 0"] = (
        hc("fixed: X after physical CT, before re-encoding")["syndrome"] == "000/000"
        and hc("fixed: X after physical CT, before re-encoding")["residual"] == "X"
        and hc("fixed: X after physical CT, before re-encoding")["unencoded_pass"] == 0
        and hc("fixed: X after physical CT, before re-encoding")["steane_pass"] == 0)
    checks["history: Z before readout passes in both arms"] = (
        hc("fixed: Z just before Alice's Z readout")["unencoded_pass"] == args.shots == hc("fixed: Z just before Alice's Z readout")["steane_pass"])
    checks["history: same-block double X -> 011/000, X, Steane 0"] = (
        hc("double X, same block (b1:d0 + b1:d1)")["syndrome"] == "011/000" and hc("double X, same block (b1:d0 + b1:d1)")["residual"] == "X"
        and hc("double X, same block (b1:d0 + b1:d1)")["steane_pass"] == 0)
    checks["report Sec. 5.4 separate test: unencoded 0, Steane all"] = (
        hc("report check: X on q1 d3 after Bell-basis gates, before Q")["unencoded_pass"] == 0
        and hc("report check: X on q1 d3 after Bell-basis gates, before Q")["steane_pass"] == args.shots)
    say("checks:")
    for k, v in checks.items():
        say(f"  [{'ok' if v else 'FAIL'}] {k}")
    say("cases:")
    for _, c in [m for m in meta if m[0] == "case"]:
        say(f"  {c['case']:<58} syndrome {c['syndrome']:<22} residual {c['residual']:<12} "
            f"unencoded {c['unencoded_pass']}/{c['unencoded_shots']}  Steane {c['steane_pass']}/{c['steane_shots']}")
    say("per stage (trials, unencoded all-pass, Steane all-pass):")
    for s in STAGES:
        ts = [t for t in trials if t["stage"] == s]
        say(f"  {s:<18} {len(ts):>3} {sum(t['unencoded_pass'] == args.shots for t in ts):>4} "
            f"{sum(t['steane_pass'] == args.shots for t in ts):>4}")
    say(f"total time {time.time() - t0:.1f}s")
    (args.out / "run_log.txt").write_text("\n".join(log) + "\n")
    if not all(checks.values()):
        sys.exit("one or more checks failed; see run_log.txt")
    if not args.no_summary:
        import summarize
        summarize.run(args.out)


if __name__ == "__main__":
    main()
