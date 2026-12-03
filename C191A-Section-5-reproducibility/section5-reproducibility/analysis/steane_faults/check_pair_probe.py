"""Sanity checks for the two-block probe used at Alice's stage (bell_pair_probe).

    python analysis/steane_faults/check_pair_probe.py

1. With recovery switched off, a logical Pauli injected on d3 before the Bell-basis gates
   must come back as that same Pauli on the same block (the residual is defined before the
   logical Bell gates), and a non-logical single X on a.d5 must come back as I.
2. With recovery on, the seven Alice cases that the v6 review re-ran with its own
   18-qubit probe (Project_Notes/2026-12-02 分析与复查/报告审查 v6/technical-verification.txt)
   must give residual I on both blocks. Their syndromes are printed for comparison.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steane_fault_study as study  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

sim = AerSimulator(method="statevector", shot_branching_enable=True)
ok = True

expected_off = {
    ("pair", "q", 3, "X", False): ("X", "I"),
    ("pair", "a", 3, "Z", False): ("I", "Z"),
    ("pair", "q", 3, "Y", False): ("Y", "I"),
    ("pair", "a", 5, "X", True): ("I", "I"),
}
original = study.extract_and_recover
study.extract_and_recover = lambda qc, data, anc, sx, sz: None      # recovery off
res = study.run_probes(sim, list(expected_off), 8, 191)
study.extract_and_recover = original
print("1. recovery switched off")
for key, want in expected_off.items():
    got = (res[key]["residual_q"], res[key]["residual_a"])
    ok &= got == want
    where = "after" if key[4] else "before"
    print(f"   {key[3]}@{key[1]}.d{key[2]} {where} Bell gates: residual q:{got[0]} a:{got[1]}  expected q:{want[0]} a:{want[1]}")

v6_cases = [("a", 2, "X", False), ("q", 2, "X", False), ("q", 6, "Y", False), ("a", 0, "Y", False),
            ("a", 5, "Z", False), ("a", 2, "Z", False), ("q", 3, "X", True)]
keys = [("pair",) + c for c in v6_cases]
res = study.run_probes(sim, keys, 8, 191)
print("2. recovery on, cases re-run in the v6 review")
for key in keys:
    v = res[key]
    ok &= (v["residual_q"], v["residual_a"]) == ("I", "I")
    where = "after" if key[4] else "before"
    print(f"   {key[3]}@{key[1]}.d{key[2]} {where} Bell gates: {v['syndrome']:<26} residual q:{v['residual_q']} a:{v['residual_a']}")
print("all checks passed" if ok else "CHECK FAILED")
raise SystemExit(0 if ok else 1)
