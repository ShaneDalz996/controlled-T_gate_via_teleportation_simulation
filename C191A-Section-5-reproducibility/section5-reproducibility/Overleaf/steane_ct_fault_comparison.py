"""Paired fault injection for the Steane-protected CT teleportation diagram.

Run in Overleaf with Qiskit and Qiskit Aer:
    python steane_ct_fault_comparison.py --seed 191 --shots 256

The 9-qubit probes use the actual physical E, syndrome circuit, recovery,
and E-dagger. They identify the effective logical Pauli or identity for the
injected fault. The 8-qubit Choi test then inserts that effective operation
at the corresponding stage of the complete teleportation protocol.
Ideal code-preserving operations are represented by their logical action.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from math import pi
from random import Random

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

from steane_ct_teleportation import (
    LOGICAL_INPUT,
    PAULIS,
    SYNDROMES,
    extract_and_recover,
    steane_encoder,
)


BOB = ("b1", "b2")
ALICE = ("q1", "a1", "q2", "a2")
STAGES = {
    "pre_ct": BOB,
    "bare_ct_out": BOB,
    "encoded_wait": BOB,
    "alice_before_Q": ALICE,
    "alice_readout": ALICE,
    "bob_after_decode": BOB,
}
PROTECTED_STAGES = ("pre_ct", "encoded_wait", "alice_before_Q")
BELL_OUTCOME_PAULI = {0: "I", 1: "X", 2: "Z", 3: "Y"}


@dataclass(frozen=True)
class Trial:
    stage: str
    wire: str
    pauli: str
    position: int | None


def sample_trials(seed, repeats):
    """Randomize positions and wires while covering all three Pauli types."""
    rng = Random(seed)
    trials = []
    for stage, wires in STAGES.items():
        sites = range(7) if stage in PROTECTED_STAGES else (None,)
        placements = [(wire, site) for wire in wires for site in sites]
        for pauli in PAULIS:
            for wire, site in rng.sample(placements, repeats):
                trials.append(Trial(stage, wire, pauli, site))
    return trials


def apply_pauli(qc, qubit, gate):
    if gate != "I":
        getattr(qc, gate.lower())(qubit)


def block_probe(faults=(), *, bare_fault="I"):
    """Identify the residual Pauli on one decoded Steane block exactly."""
    data = QuantumRegister(7, "d")
    ref, anc = QuantumRegister(1, "ref"), QuantumRegister(1, "anc")
    sx, sz = ClassicalRegister(3, "sx"), ClassicalRegister(3, "sz")
    out = ClassicalRegister(2, "out")
    qc = QuantumCircuit(data, ref, anc, sx, sz, out)
    inp = data[LOGICAL_INPUT]
    encoder = steane_encoder()
    qc.h(ref[0])
    qc.cx(ref[0], inp)
    apply_pauli(qc, inp, bare_fault)
    qc.compose(encoder, qubits=data, inplace=True)
    for gate, position in faults:
        apply_pauli(qc, data[position], gate)
    extract_and_recover(qc, data, anc[0], sx, sz)
    qc.compose(encoder.inverse(), qubits=data, inplace=True)
    qc.cx(ref[0], inp)
    qc.h(ref[0])
    qc.measure([inp, ref[0]], out)
    return qc


def build_choi_test(trial=None, effect="I"):
    """Compare Bob's two-qubit channel with direct CT, including all Bell bits."""
    q, a, b = (QuantumRegister(2, name) for name in ("q", "a", "b"))
    ref = QuantumRegister(2, "ref")
    m, out = ClassicalRegister(4, "m"), ClassicalRegister(4, "out")
    qc = QuantumCircuit(q, a, b, ref, m, out)
    wires = {"q1": q[0], "q2": q[1], "a1": a[0], "a2": a[1], "b1": b[0], "b2": b[1]}

    def inject(stage):
        if trial is not None and trial.stage == stage:
            apply_pauli(qc, wires[trial.wire], effect)

    # Prepare two independent Bell pairs with reference qubits to sample the
    # whole two-qubit input channel. They never enter the resource or recovery.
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
        if trial is not None and trial.stage == "alice_readout":
            for name in (f"q{i+1}", f"a{i+1}"):
                if trial.wire == name:
                    apply_pauli(qc, wires[name], effect)
        qc.measure(q[i], m[2*i])
        qc.measure(a[i], m[2*i+1])

    inject("bob_after_decode")
    for i in range(2):
        with qc.if_test((m[2*i+1], 1)):
            qc.x(b[i])
            qc.cp(pi / 2, b[0], b[1])
            qc.tdg(b[1-i])
    for i in range(2):
        with qc.if_test((m[2*i], 1)):
            qc.z(b[i])

    # Undo the target CT and then undo both reference Bell preparations.
    qc.cp(-pi / 4, b[0], b[1])
    qc.cx(ref, b)
    qc.h(ref)
    qc.measure([ref[0], b[0], ref[1], b[1]], out)
    return qc


def run_circuits(sim, circuits, shots, seed):
    compiled = transpile(circuits, sim, optimization_level=0, num_processes=1)
    result = sim.run(compiled, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(result.status)
    return [result.get_counts(i).int_outcomes() for i in range(len(circuits))]


def logical_probes(sim, trials, seed):
    """Run and verify the unique physical syndrome circuits used in the sweep."""
    probe_keys = [((), "I"), ((("X", 0), ("X", 1)), "I")]
    for trial in trials:
        if trial.stage in PROTECTED_STAGES:
            probe_keys.append((((trial.pauli, trial.position),), "I"))
        elif trial.stage == "bare_ct_out":
            probe_keys.append(((), trial.pauli))
    probe_keys = list(dict.fromkeys(probe_keys))
    counts_by_probe = run_circuits(
        sim, [block_probe(faults, bare_fault=bare) for faults, bare in probe_keys], 8, seed
    )
    outcomes = {}
    for (faults, bare), counts in zip(probe_keys, counts_by_probe):
        if len(counts) != 1 or sum(counts.values()) != 8:
            raise AssertionError(f"Non-deterministic block probe: {faults}, {bare}: {counts}")
        word = next(iter(counts))
        x, z, effect = word & 7, (word >> 3) & 7, BELL_OUTCOME_PAULI[word >> 6]
        expected_x = expected_z = 0
        for pauli, position in faults:
            if pauli in ("X", "Y"):
                expected_x ^= SYNDROMES[position]
            if pauli in ("Z", "Y"):
                expected_z ^= SYNDROMES[position]
        expected_effect = "X" if len(faults) == 2 else bare
        if (x, z, effect) != (expected_x, expected_z, expected_effect):
            raise AssertionError(f"Unexpected block result for {faults}, {bare}: {(x, z, effect)}")
        outcomes[(faults, bare)] = (x, z, effect)
    return outcomes


def run_comparison(seed, shots, repeats):
    trials = sample_trials(seed, repeats)
    sim = AerSimulator(method="statevector", max_parallel_threads=4, shot_branching_enable=True)
    probes = logical_probes(sim, trials, seed)
    recovered = []
    circuits = [build_choi_test()]
    for trial in trials:
        x, z, effective = None, None, trial.pauli
        if trial.stage in PROTECTED_STAGES:
            x, z, effective = probes[(((trial.pauli, trial.position),), "I")]
        elif trial.stage == "bare_ct_out":
            x, z, effective = probes[((), trial.pauli)]
        recovered.append((x, z, effective))
        circuits.extend((build_choi_test(trial, trial.pauli), build_choi_test(trial, effective)))
    double_x, double_z, double_effect = probes[((("X", 0), ("X", 1)), "I")]
    circuits.append(build_choi_test(Trial("encoded_wait", "b1", "X", 0), double_effect))
    counts_by_case = run_circuits(sim, circuits, shots, seed)

    successes = []
    branch_counts = []
    for counts in counts_by_case:
        if sum(counts.values()) != shots:
            raise AssertionError("Missing Aer shots")
        successes.append(sum(count for key, count in counts.items() if key >> 4 == 0))
        branch_counts.append(len({key & 15 for key in counts}))
    if successes[0] != shots or successes[-1] != 0:
        raise AssertionError("Clean or two-fault control differed from its predicted result")

    summaries = defaultdict(lambda: [0, 0, 0, 0])
    print(f"seed={seed}, {shots} shots per arm, {len(trials)} paired trials")
    print(f"Clean baseline: {successes[0]}/{shots} pass, {branch_counts[0]} Bell branches")
    print(f"{'stage':<18} {'wire':<4} {'fault':<6} {'syndrome':<9} {'effect':<7} {'bare':>6} {'Steane':>6}")
    for i, (trial, (x, z, effective)) in enumerate(zip(trials, recovered)):
        bare_n, coded_n = successes[2*i+1:2*i+3]
        reading_z = trial.stage == "alice_readout" and trial.pauli == "Z"
        corrected = trial.stage in PROTECTED_STAGES
        if bare_n != (shots if reading_z else 0) or coded_n != (shots if reading_z or corrected else 0):
            raise AssertionError(f"Unexpected Choi return counts for {trial}: {(bare_n, coded_n)}")
        row = summaries[trial.stage]
        row[0] += 1
        row[1] += bare_n == shots
        row[2] += coded_n == shots
        row[3] += bare_n < shots and coded_n == shots
        fault = trial.pauli + (f"@d{trial.position}" if trial.position is not None else "")
        syndrome = "-" if x is None else f"{x:03b}/{z:03b}"
        print(f"{trial.stage:<18} {trial.wire:<4} {fault:<6} {syndrome:<9} {effective:<7} {bare_n:>6} {coded_n:>6}")

    print("\nstage,trial_count,bare_pass,steane_pass,corrected_by_steane")
    for stage, row in summaries.items():
        print(stage + "," + ",".join(map(str, row)))
    print(f"Two-site stress case X@d0 X@d1: {double_x:03b}/{double_z:03b}, "
          f"logical {double_effect}, {successes[-1]}/{shots} pass")
    print(f"Minimum Bell branches observed per circuit: {min(branch_counts)}/16")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=191)
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=2,
                        help="number of distinct placements per Pauli at each stage")
    args = parser.parse_args()
    if args.seed < 0 or args.shots < 1:
        parser.error("use a nonnegative seed and positive shots")
    run_comparison(args.seed, args.shots, args.repeats)


if __name__ == "__main__":
    main()
