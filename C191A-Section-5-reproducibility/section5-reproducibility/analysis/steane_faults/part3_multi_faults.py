"""Part 3: several faults at once.

Run from the project root:

    python analysis/steane_faults/part3_multi_faults.py

(a) k simultaneous faults. k = 1 is enumerated exactly (as in Part 2). For k = 2, 3, ...,
    k distinct locations are drawn uniformly
    from all locations of a version (circuit_model.py) and each gets X or Z with equal
    probability. Mean pass probability F_e over the samples, with its standard error.
(b) Independent noise on the whole circuit. Every location independently suffers X or Z
    (equally likely) with probability p. Given the number of faults k, the faulty set is a
    uniformly random k-subset, so
        P_fail(p) = sum_k Binomial(k; n, p) * (1 - mean F_e with k faults),
    which reuses the samples of (a). The probability mass beyond the largest sampled k is
    reported (it is below 1e-6 on the whole grid) and counted as failure.
(c) Noise only while Bob waits for Alice's bits (encoded storage). Each of Bob's 14 data
    qubits (Steane) or 2 qubits (unencoded) independently suffers X or Z with probability
    p, between re-encoding and the storage recovery. Exact: each block's logical residual
    is enumerated over all 3^7 patterns, and the two blocks are combined with the exact
    bare evaluator. The factorization is checked against the full model on random patterns.
(d) All pairs of storage faults, sorted into: same block and same Pauli type, same block
    and different type, different blocks.
Outputs: results/part3/part3_k_faults.csv, part3_iid_sweep.csv, part3_storage_exact.csv,
part3_storage_pairs.csv, part3_log.txt.
"""
import argparse
import csv
import itertools
import sys
import time
from math import comb, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_model as cm  # noqa: E402

P_GRID = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]
P_STORAGE = sorted({float(f"{x:.4g}") for x in np.geomspace(1e-4, 0.5, 41)} | set(P_GRID) | {0.05, 0.1, 0.2, 0.3})


def k_faults(version, k_max, samples_small, samples_large, rng):
    locs = cm.steane_locations() if version == "steane" else cm.unencoded_locations()
    out = []
    exact1 = np.array([cm.fe([(l, p)]) for l in locs for p in "XZ"])
    out.append({"version": version, "k": 1, "samples": f"all {len(exact1)}", "mean_pass": exact1.mean(), "se": 0.0,
                "frac_pass_1": float(np.mean(exact1 > 1 - 1e-9)), "frac_pass_0": float(np.mean(exact1 < 1e-9))})
    for k in range(2, min(k_max, len(locs)) + 1):
        n = samples_small if k <= 20 else samples_large
        vals = np.empty(n)
        for i in range(n):
            idx = rng.choice(len(locs), size=k, replace=False)
            paulis = rng.choice(["X", "Z"], size=k)
            vals[i] = cm.fe([(locs[j], str(p)) for j, p in zip(idx, paulis)])
        out.append({"version": version, "k": k, "samples": n, "mean_pass": vals.mean(),
                    "se": vals.std(ddof=1) / sqrt(n), "frac_pass_1": float(np.mean(vals > 1 - 1e-9)),
                    "frac_pass_0": float(np.mean(vals < 1e-9))})
    return out, len(locs)


def iid_sweep(version, kf, n_loc):
    mean = {0: (1.0, 0.0)}
    mean.update({r["k"]: (r["mean_pass"], r["se"]) for r in kf if r["version"] == version})
    k_max = max(mean)
    rows = []
    for p in P_GRID:
        w = [comb(n_loc, k) * p ** k * (1 - p) ** (n_loc - k) for k in range(k_max + 1)]
        tail = max(0.0, 1 - sum(w))
        fail = sum(wk * (1 - mean[k][0]) for k, wk in enumerate(w)) + tail
        se = sqrt(sum((wk * mean[k][1]) ** 2 for k, wk in enumerate(w)))
        A = (1 - mean[1][0]) * n_loc                     # exact: k = 1 is enumerated
        rows.append({"version": version, "scope": "whole circuit", "p": p, "mean_faults": n_loc * p,
                     "failure": fail, "se": se, "tail_mass_counted_as_failure": tail,
                     "first_order_A_p": A * p})
    return rows


# ----------------------------------------------------------------------------- storage
def storage_locations(version):
    if version == "unencoded":
        return {b: [next(l for l in cm.unencoded_locations() if l.index == 12 and l.wire == b)] for b in ("b1", "b2")}
    return {b: [cm.find("steane", "D CT window", f"{b}.d{k}", kind="frame") for k in range(7)] for b in ("b1", "b2")}


def block_residual_polys(version):
    """For one block: R -> {w: count of patterns with w faults giving residual R}."""
    locs = storage_locations(version)["b1"]
    polys = {r: {} for r in "IXZY"}
    for pattern in itertools.product("IXZ", repeat=len(locs)):
        faults = [(l, p) for l, p in zip(locs, pattern) if p != "I"]
        if version == "steane":
            r = cm.frame_run(faults)[2][0] if faults else "I"
        else:
            r = pattern[0]
        w = sum(p != "I" for p in pattern)
        polys[r][w] = polys[r].get(w, 0) + 1
    return polys, len(locs)


def residual_table():
    T = {}
    for r1, r2 in itertools.product("IXZY", repeat=2):
        T[(r1, r2)] = cm.entanglement_fidelity(cm.bare_eval([("pre", cm.IDX_LAST, "b1", r1), ("pre", cm.IDX_LAST, "b2", r2)]))
    return T


def storage_failure(polys, n, T, p):
    prob = {r: sum(c * (p / 2) ** w * (1 - p) ** (n - w) for w, c in polys[r].items()) for r in "IXZY"}
    ok = sum(prob[a] * prob[b] * T[(a, b)] for a in "IXZY" for b in "IXZY")
    return 1 - ok, 1 - prob["I"]


def storage_exact(T):
    rows, curves = [], {}
    for version in ("unencoded", "steane"):
        polys, n = block_residual_polys(version)
        curves[version] = lambda p, polys=polys, n=n: storage_failure(polys, n, T, p)[0]
        for p in P_STORAGE:
            fail, block = storage_failure(polys, n, T, p)
            rows.append({"version": version, "scope": "storage only", "p": p, "qubits": 2 * n, "failure": fail,
                         "P_logical_error_per_block": block})
    lo, hi = 0.01, 0.5                       # Steane below unencoded at lo, above at hi
    d = lambda p: curves["steane"](p) - curves["unencoded"](p)
    assert d(lo) < 0 < d(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if d(mid) < 0 else (lo, mid)
    return rows, (lo + hi) / 2


def check_factorization(T, rng, n):
    locs = storage_locations("steane")
    bad = 0
    for _ in range(n):
        faults = [(l, str(rng.choice(["X", "Z"]))) for b in ("b1", "b2") for l in locs[b] if rng.random() < 0.3]
        full = cm.fe(faults)
        r = [cm.frame_run([f for f in faults if f[0].wire.startswith(b)])[2][i] if any(f[0].wire.startswith(b) for f in faults) else "I"
             for i, b in enumerate(("b1", "b2"))]
        bad += abs(full - T[tuple(r)]) > 1e-9
    return bad


def storage_pairs():
    rows = []
    for version in ("unencoded", "steane"):
        locs = storage_locations(version)
        halves = [(b, l, p) for b in ("b1", "b2") for l in locs[b] for p in "XZ"]
        cats = {}
        for (b1, l1, p1), (b2, l2, p2) in itertools.combinations(halves, 2):
            if b1 != b2:
                cat = "different blocks"
            elif p1 == p2:
                cat = "same block, same type (X+X or Z+Z)"
            else:
                cat = "same block, X+Z" + (" on one qubit" if l1 is l2 else " on different qubits")
            F = cm.fe([(l1, p1), (l2, p2)])
            c = cats.setdefault(cat, [0, 0])
            c[0] += 1
            c[1] += F
        for cat, (n, s) in sorted(cats.items()):
            rows.append({"version": version, "category": cat, "pairs": n, "mean_pass": s / n})
    return rows


def _fmt(v):
    return f"{v:.6g}" if isinstance(v, float) else v


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "part3")
    ap.add_argument("--seed", type=int, default=191)
    ap.add_argument("--samples", type=int, default=2000, help="samples per k for k <= 20")
    ap.add_argument("--samples-large", type=int, default=500, help="samples per k for k > 20")
    ap.add_argument("--kmax", type=int, default=60)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    log = []
    kf, sweep, n_loc = [], [], {}
    for version in ("unencoded", "steane"):
        rows, n = k_faults(version, args.kmax, args.samples, args.samples_large, rng)
        kf += rows
        n_loc[version] = n
        log.append(f"(a) {version}: k = 1..{rows[-1]['k']} faults sampled ({time.time() - t0:.0f}s)")
    for version in ("unencoded", "steane"):
        sweep += iid_sweep(version, kf, n_loc[version])
    T = residual_table()
    storage, crossover = storage_exact(T)
    bad = check_factorization(T, rng, 300)
    pairs = storage_pairs()
    _write(args.out / "part3_k_faults.csv", kf)
    _write(args.out / "part3_iid_sweep.csv", sweep)
    _write(args.out / "part3_storage_exact.csv", storage)
    _write(args.out / "part3_storage_pairs.csv", pairs)
    A = {v: n_loc[v] * (1 - next(r["mean_pass"] for r in kf if r["version"] == v and r["k"] == 1)) for v in n_loc}
    _write(args.out / "part3_summary.csv", [
        {"quantity": "storage-only crossover p (Steane failure = unencoded failure)", "value": crossover},
        {"quantity": "storage-only Steane failure / p^2 as p -> 0", "value": next(r["failure"] for r in storage if r["version"] == "steane") / P_STORAGE[0] ** 2},
        {"quantity": "whole-circuit first-order coefficient A, unencoded", "value": A["unencoded"]},
        {"quantity": "whole-circuit first-order coefficient A, Steane", "value": A["steane"]},
        {"quantity": "locations, unencoded", "value": n_loc["unencoded"]},
        {"quantity": "locations, Steane", "value": n_loc["steane"]},
    ])
    for r in kf:
        if r["k"] in (1, 2, 3, 4, 5, 10, 20):
            log.append(f"    k={r['k']:<2} {r['version']:<9} mean pass {r['mean_pass']:.4f} +- {r['se']:.4f}")
    for r in sweep:
        log.append(f"(b) p={r['p']:<7g} {r['version']:<9} failure {r['failure']:.4g} +- {r['se']:.2g} "
                   f"(first order {r['first_order_A_p']:.4g}, tail {r['tail_mass_counted_as_failure']:.1e})")
    for r in storage:
        if r["p"] in (1e-4, 0.001, 0.01, 0.1, 0.5) or abs(r["p"] - 0.1) < 0.02:
            log.append(f"(c) p={r['p']:<7g} {r['version']:<9} storage-only failure {r['failure']:.4g}")
    log.append(f"(c) storage-only crossover: Steane fails less than unencoded for p < {crossover:.4f}")
    log.append(f"(c) factorization check: {300 - bad}/300 random storage patterns agree with the full model")
    for r in pairs:
        log.append(f"(d) {r['version']:<9} {r['category']:<40} {r['pairs']:>4} pairs, mean pass {r['mean_pass']:.4f}")
    log.append(f"done ({time.time() - t0:.0f}s)")
    (args.out / "part3_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
