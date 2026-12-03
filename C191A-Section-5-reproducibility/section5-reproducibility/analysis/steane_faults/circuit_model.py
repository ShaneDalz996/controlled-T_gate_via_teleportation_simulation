"""Gate-level single- and multi-fault model of the report's CT teleportation circuit.

Two versions of the protocol are modeled at the level of individual gates:

* ``steane``: the circuit of report Sec. 5.3 (Alice applies the transversal Bell-basis
  gates, then recovery Q on all four blocks, then decodes and measures d3). Encoder and
  syndrome round follow ``Overleaf/steane_ct_teleportation.py`` gate for gate (checked
  by ``part_validation.py``).
* ``unencoded``: the bare six-qubit circuit, with CT and CS written as phase gates and CNOTs
  exactly as on the unencoded fault map.

A *location* is "right after one operation, on one qubit it acts on". Recovery rounds add
one location per data qubit after the lookup correction. The input qubit q.d3 / q is taken
as ideal. A fault is a Pauli X or Z (Y = both) at a location.

Evaluation is exact (no sampling):
* Pauli frames are pushed through every Clifford part of the Steane circuit (encoders,
  transversal gates, syndrome extraction with lookup recovery, decoders, readout). Syndrome
  bits follow from the frame; the recovery applies the looked-up correction to the frame.
* The parts that contain non-Clifford gates (the physical CT window and Bob's feedforward)
  are evaluated with an exact six-qubit linear-algebra model, which also handles every Bell
  branch. The frame enters it as: a Pauli on Bob's d3 qubits before CT, flips of Alice's
  four recorded bits, and a Pauli on Bob's d3 qubits before feedforward.
Result: Bob's unnormalized output map M_m for each of the 16 outcomes m. The pass
probability of the reference-Bell-pair check is the entanglement fidelity
    F_e = sum_m |Tr(U^dag M_m)|^2 / 16,
and for a given input psi the probability that Bob's output is correct is
    P(psi) = sum_m |<U psi| M_m psi>|^2.
"""
import itertools
from dataclasses import dataclass

import numpy as np

CHECKS = ((0, 3, 4, 6), (1, 3, 5, 6), (2, 4, 5, 6))
SYNDROMES = tuple(sum(1 << j for j, s in enumerate(CHECKS) if p in s) for p in range(7))
SITE = {s: p for p, s in enumerate(SYNDROMES)}
D3 = 3
BLOCKS = ("q1", "a1", "q2", "a2", "b1", "b2")

# ---------------------------------------------------------------- matrices
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
W = np.exp(1j * np.pi / 4)
U_CT = np.diag([1, 1, 1, W])


def P(theta):
    return np.diag([1, np.exp(1j * theta)])


PAULI = {"I": I2, "X": X, "Z": Z, "Y": X @ Z}


def pauli_name(x, z):
    return {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(x, z)]


# ---------------------------------------------------------------- unencoded / logical layer
WIRES = {"q1": 0, "a1": 1, "q2": 2, "a2": 3, "b1": 4, "b2": 5}


def _cp(theta, a, b):
    """Controlled phase as two half-angle phases, CX, phase, CX (CP decomposition)."""
    return [("1", P(theta / 2), a, f"P({theta / 2:.3f})"), ("1", P(theta / 2), b, f"P({theta / 2:.3f})"),
            ("CX", a, b), ("1", P(-theta / 2), b, f"P({-theta / 2:.3f})"), ("CX", a, b)]


# Pre-measurement part of the bare circuit. "R" marks the preparation of a fresh |0> qubit
# (identity on the state; it only provides a fault location).
PRE = ([("R", "a1"), ("R", "a2"), ("R", "b1"), ("R", "b2"),
        ("1", H, "a1", "H"), ("1", H, "a2", "H"), ("CX", "a1", "b1"), ("CX", "a2", "b2")]
       + _cp(np.pi / 4, "b1", "b2")
       + [("CX", "q1", "a1"), ("CX", "q2", "a2"), ("1", H, "q1", "H"), ("1", H, "q2", "H")])
IDX_BEFORE_CT = 7               # after CX a2->b2; Bob's qubits are idle until the CT gates
CT_RANGE = range(8, 13)         # the five gates of CP(pi/4)
IDX_LAST = len(PRE) - 1         # after the last Alice gate, just before the measurements
FF_BLOCKS = {
    "t1": [("1", X, "b1", "X")] + _cp(np.pi / 2, "b1", "b2") + [("1", P(-np.pi / 4), "b2", "Tdg")],
    "t2": [("1", X, "b2", "X")] + _cp(np.pi / 2, "b1", "b2") + [("1", P(-np.pi / 4), "b1", "Tdg")],
    "s1": [("1", Z, "b1", "Z")],
    "s2": [("1", Z, "b2", "Z")],
}
SEG_BARE = {**{i: "A prepare" for i in range(4)}, **{i: "B Bell pairs" for i in range(4, 8)},
            **{i: "D CT window" for i in CT_RANGE}, **{i: "E Alice Bell gates" for i in range(13, 17)}}


def op_wires(op):
    if op[0] == "CX":
        return [op[1], op[2]]
    return [op[2]] if op[0] == "1" else [op[1]]


def _apply1(state, G, w):
    ax = WIRES[w]
    return np.moveaxis(np.tensordot(G, state, axes=([1], [ax])), 0, ax)


def _apply_cx(state, c, t):
    ac, at = WIRES[c], WIRES[t]
    s = state.copy()
    idx = [slice(None)] * state.ndim
    idx[ac] = 1
    sub = s[tuple(idx)]
    s[tuple(idx)] = np.flip(sub, axis=at - (at > ac))
    return s


def _apply_op(state, op):
    if op[0] == "1":
        return _apply1(state, op[1], op[2])
    if op[0] == "CX":
        return _apply_cx(state, op[1], op[2])
    return state                                          # "R": identity


def _bob_apply1(vec, G, w):                               # vec: (2, 2, 4) over b1, b2, input column
    ax = 0 if w == "b1" else 1
    return np.moveaxis(np.tensordot(G, vec, axes=([1], [ax])), 0, ax)


def _bob_apply_cx(vec):
    v = vec.copy()
    v[1] = v[1][::-1]
    return v


def _initial_state():
    """Six-qubit state (axes q1 a1 q2 a2 b1 b2) times 4 input columns |x1 x2> on (q1, q2)."""
    st = np.zeros((2,) * 6 + (4,), complex)
    for col in range(4):
        x1, x2 = col >> 1, col & 1
        st[x1, 0, x2, 0, 0, 0, col] = 1
    return st


def bare_eval(injections=()):
    """Exact evaluation of the bare protocol with Pauli injections.

    injections: iterable of (segment, index, wire, pauli) with segment "pre" (after PRE[index])
    or one of "t1", "t2", "s1", "s2" (after FF_BLOCKS[segment][index], only in branches
    where that block runs). Returns the list of 16 output maps M_m (4x4), m = s1 t1 s2 t2.
    """
    pre_inj, ff_inj = {}, {}
    for seg, idx, w, p in injections:
        if p == "I":
            continue
        (pre_inj if seg == "pre" else ff_inj).setdefault((seg, idx), []).append((w, p))
    st = _initial_state()
    for i, op in enumerate(PRE):
        st = _apply_op(st, op)
        for w, p in pre_inj.get(("pre", i), ()):
            st = _apply1(st, PAULI[p], w)
    maps = []
    for m in itertools.product((0, 1), repeat=4):
        s1, t1, s2, t2 = m
        bob = st[s1, t1, s2, t2]                          # (2, 2, 4): b1, b2, input column
        for name, run in (("t1", t1), ("t2", t2), ("s1", s1), ("s2", s2)):
            if not run:
                continue
            for j, op in enumerate(FF_BLOCKS[name]):
                bob = _bob_apply_cx(bob) if op[0] == "CX" else _bob_apply1(bob, op[1], op[2])
                for w, p in ff_inj.get((name, j), ()):
                    bob = _bob_apply1(bob, PAULI[p], w)
        maps.append(bob.reshape(4, 4))
    return maps


def entanglement_fidelity(maps):
    return float(sum(abs(np.trace(U_CT.conj().T @ M)) ** 2 for M in maps) / 16)


def input_pass_probability(maps, psi):
    psi = np.asarray(psi, complex)
    psi = psi / np.linalg.norm(psi)
    ideal = U_CT @ psi
    return float(sum(abs(np.vdot(ideal, M @ psi)) ** 2 for M in maps))


# ---------------------------------------------------------------- Steane circuit (report design)
def _encoder(blk):
    d = lambda k: f"{blk}.d{k}"
    ops = [("CX", d(D3), d(4)), ("CX", d(D3), d(5))]
    for piv, sup in enumerate(CHECKS):
        ops.append(("H", d(piv)))
        ops += [("CX", d(piv), d(t)) for t in sup[1:]]
    return ops


def _decoder(blk):
    return list(reversed(_encoder(blk)))


def _qround(blk):
    anc = "p1" if blk.endswith("1") else "p2"
    d = lambda k: f"{blk}.d{k}"
    ops = []
    for j, sup in enumerate(CHECKS):
        ops += [("R", anc)] + [("CX", d(k), anc) for k in sup] + [("M", anc, (blk, "sx", j))]
    for j, sup in enumerate(CHECKS):
        ops += [("R", anc), ("H", anc)] + [("CX", anc, d(k)) for k in sup] + [("H", anc), ("M", anc, (blk, "sz", j))]
    ops.append(("REC", blk))
    return ops


def _build_steane():
    ops, seg = [], []

    def add(lst, s):
        ops.extend(lst)
        seg.extend([s] * len(lst))

    scratch = (0, 1, 2, 4, 5, 6)
    add([("R", f"{b}.d{k}") for b in BLOCKS for k in scratch] + [("R", f"{b}.d{D3}") for b in ("a1", "a2", "b1", "b2")],
        "A prepare")
    add([o for b in BLOCKS for o in _encoder(b)], "A prepare")
    add([("H", f"{a}.d{k}") for a in ("a1", "a2") for k in range(7)]
        + [("CX", f"{a}.d{k}", f"{b}.d{k}") for a, b in (("a1", "b1"), ("a2", "b2")) for k in range(7)], "B Bell pairs")
    add([o for b in ("a1", "a2", "b1", "b2") for o in _qround(b)], "C resource recovery")
    add([o for b in ("b1", "b2") for o in _decoder(b)]
        + [("DISC", f"{b}.d{k}") for b in ("b1", "b2") for k in scratch]
        + [("CT",)]
        + [("R", f"{b}.d{k}") for b in ("b1", "b2") for k in scratch]
        + [o for b in ("b1", "b2") for o in _encoder(b)], "D CT window")
    add([("CX", f"{q}.d{k}", f"{a}.d{k}") for q, a in (("q1", "a1"), ("q2", "a2")) for k in range(7)]
        + [("H", f"{q}.d{k}") for q in ("q1", "q2") for k in range(7)], "E Alice Bell gates")
    add([o for b in ("q1", "q2", "a1", "a2") for o in _qround(b)], "F Alice recovery")
    add([o for b in ("q1", "a1", "q2", "a2") for o in _decoder(b)]
        + [("MD3", f"{b}.d{D3}", i) for i, b in enumerate(("q1", "a1", "q2", "a2"))], "G Alice decode and readout")
    add([o for b in ("b1", "b2") for o in _qround(b)], "H Bob storage recovery")
    add([o for b in ("b1", "b2") for o in _decoder(b)] + [("FF",)], "I Bob decode")
    return ops, seg


STEANE_OPS, STEANE_SEG = _build_steane()
IDX_CT = STEANE_OPS.index(("CT",))
IDX_FF = STEANE_OPS.index(("FF",))


@dataclass(frozen=True)
class Location:
    version: str
    kind: str          # "frame" (Clifford part of the Steane circuit) or "bare" (six-qubit layer)
    index: int         # op index in STEANE_OPS (frame) or in PRE / FF block (bare)
    wire: str          # qubit name
    segment: str
    op: str            # short description of the operation just before the fault
    block: str = "pre"  # bare only: "pre" or a feedforward block name

    @property
    def key(self):
        return f"{self.version}|{self.kind}|{self.block}|{self.index}|{self.wire}"


def _describe(op):
    if op[0] == "CX":
        return f"CX {op[1]}->{op[2]}"
    if op[0] == "1":
        return f"{op[3]} {op[2]}"
    if op[0] == "REC":
        return f"recovery {op[1]}"
    return f"{op[0]} {op[1]}"


def _bare_locations(version, ct_segment="D CT window", include_pre=True):
    locs = []
    for i, op in enumerate(PRE):
        if not include_pre and i not in CT_RANGE:
            continue
        for w in op_wires(op):
            locs.append(Location(version, "bare", i, w, SEG_BARE[i] if i not in CT_RANGE else ct_segment, _describe(op)))
    return locs


def _ff_locations(version):
    locs = []
    for name, block in FF_BLOCKS.items():
        for j, op in enumerate(block):
            for w in op_wires(op):
                locs.append(Location(version, "bare", j, w, "J feedforward", f"[{name}] " + _describe(op), name))
    return locs


def unencoded_locations():
    return _bare_locations("unencoded") + _ff_locations("unencoded")


def steane_locations():
    locs = []
    for i, op in enumerate(STEANE_OPS):
        t = op[0]
        if t in ("R", "H"):
            locs.append(Location("steane", "frame", i, op[1], STEANE_SEG[i], _describe(op)))
        elif t == "CX":
            for w in (op[1], op[2]):
                locs.append(Location("steane", "frame", i, w, STEANE_SEG[i], _describe(op)))
        elif t == "REC":
            for k in range(7):
                locs.append(Location("steane", "frame", i, f"{op[1]}.d{k}", STEANE_SEG[i], _describe(op)))
        elif t == "CT":
            locs += [Location("steane", "bare", l.index, l.wire, STEANE_SEG[i], l.op) for l in _bare_locations("steane", include_pre=False)]
        elif t == "FF":
            locs += _ff_locations("steane")
    return locs


# ---------------------------------------------------------------- Pauli-frame propagation
def propagate(ops, by_idx, start=0):
    """Push Pauli frames through a list of Clifford ops (same op tuples as STEANE_OPS).

    by_idx maps an op index to a list of (wire, pauli) applied right after that op.
    Returns a dict with the final frame, Alice's bit flips, the frames at the CT and FF
    markers, and whether any recovery applied a nonzero correction."""
    fr = {}
    g = lambda q: fr.setdefault(q, [0, 0])
    rec, flips, active = {}, [0, 0, 0, 0], False
    e_pre, f_out = ("I", "I"), ("I", "I")
    for i in range(start, len(ops)):
        op = ops[i]
        t = op[0]
        if t == "H":
            f = g(op[1])
            f[0], f[1] = f[1], f[0]
        elif t == "CX":
            c, tg = g(op[1]), g(op[2])
            tg[0] ^= c[0]
            c[1] ^= tg[1]
        elif t in ("R", "DISC"):
            fr[op[1]] = [0, 0]
        elif t == "M":
            rec[op[2]] = g(op[1])[0]
        elif t == "REC":
            blk = op[1]
            for kind, part in (("sx", 0), ("sz", 1)):
                s = sum(rec.get((blk, kind, j), 0) << j for j in range(3))
                if s:
                    active = True
                    g(f"{blk}.d{SITE[s]}")[part] ^= 1
        elif t == "CT":
            e_pre = (pauli_name(*g("b1.d3")), pauli_name(*g("b2.d3")))
            fr["b1.d3"], fr["b2.d3"] = [0, 0], [0, 0]
        elif t == "MD3":
            flips[op[2]] = g(op[1])[0]
        elif t == "FF":
            f_out = (pauli_name(*g("b1.d3")), pauli_name(*g("b2.d3")))
        for w, p in by_idx.get(i, ()):
            f = g(w)
            f[0] ^= p in ("X", "Y")
            f[1] ^= p in ("Z", "Y")
    return {"frame": fr, "flips": tuple(flips), "e_pre": e_pre, "f_out": f_out, "active": active, "rec": rec}


def frame_run(faults):
    """faults: list of (Location, pauli) with kind == "frame". Returns E_pre, flips, F_out, active."""
    by_idx = {}
    for loc, p in faults:
        if p != "I":
            by_idx.setdefault(loc.index, []).append((loc.wire, p))
    start = min(by_idx) if by_idx else len(STEANE_OPS)
    r = propagate(STEANE_OPS, by_idx, start)
    return r["e_pre"], r["flips"], r["f_out"], r["active"]


def _steane_injections(faults):
    frame = [(l, p) for l, p in faults if l.kind == "frame"]
    bare = [(l, p) for l, p in faults if l.kind == "bare"]
    e_pre, flips, f_out, active = frame_run(frame)
    inj = [("pre", IDX_BEFORE_CT, "b1", e_pre[0]), ("pre", IDX_BEFORE_CT, "b2", e_pre[1])]
    inj += [(l.block, l.index, l.wire, p) for l, p in bare]
    inj += [("pre", IDX_LAST, w, "X") for w, f in zip(("q1", "a1", "q2", "a2"), flips) if f]
    inj += [("pre", IDX_LAST, "b1", f_out[0]), ("pre", IDX_LAST, "b2", f_out[1])]
    return inj, {"E_pre": "".join(e_pre), "flips": "".join(map(str, flips)), "F_out": "".join(f_out), "active": active}


_BARE_CACHE = {}


def _bare_cached(inj):
    key = tuple(sorted((seg, idx, w, p) for seg, idx, w, p in inj if p != "I"))
    if key not in _BARE_CACHE:
        _BARE_CACHE[key] = bare_eval(key)
    return _BARE_CACHE[key]


def evaluate(faults):
    """faults: list of (Location, pauli), all from one version. Returns (maps, info)."""
    if not faults:
        return _bare_cached(()), {}
    versions = {l.version for l, _ in faults}
    if len(versions) != 1:
        raise ValueError("faults from both versions in one call")
    if versions == {"unencoded"}:
        return _bare_cached([(l.block, l.index, l.wire, p) for l, p in faults]), {}
    inj, info = _steane_injections(faults)
    return _bare_cached(inj), info


def fe(faults):
    return entanglement_fidelity(evaluate(faults)[0])


def find(version, segment, wire, *, last=True, kind=None, op_prefix=None):
    """First or last location of a version in a segment on a wire (for named stages)."""
    locs = steane_locations() if version == "steane" else unencoded_locations()
    hits = [l for l in locs if l.segment == segment and l.wire == wire and (kind is None or l.kind == kind)
            and (op_prefix is None or l.op.startswith(op_prefix))]
    if not hits:
        raise KeyError((version, segment, wire))
    return hits[-1] if last else hits[0]


if __name__ == "__main__":
    print("Steane ops:", len(STEANE_OPS), "| locations: steane", len(steane_locations()), "unencoded", len(unencoded_locations()))
    print("clean F_e:", fe([]), "| Steane clean via frame:", entanglement_fidelity(bare_eval(_steane_injections([])[0])))
