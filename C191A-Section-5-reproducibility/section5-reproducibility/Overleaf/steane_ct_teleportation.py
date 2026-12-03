"""Controlled-T gate teleportation with single-block Steane error correction.

Run the Aer validation suite:
    python steane_ct_teleportation.py
Print the complete circuit (one Y error at data position d3):
    python steane_ct_teleportation.py --draw

The data positions d0,...,d6 are zero-based. Bob's b1 wire is d3.
Input amplitudes are ordered |q1 q2> = |00>, |01>, |10>, |11>.
"""

import argparse
from collections import Counter

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import StatePreparation


# Supports of both the Z-type and X-type Steane stabilizer generators.
# Check j is stored in register bit j (check 0 is the least significant).
CHECKS = ((0, 3, 4, 6), (1, 3, 5, 6), (2, 4, 5, 6))
SYNDROMES = tuple(
    sum(1 << check for check, support in enumerate(CHECKS) if position in support)
    for position in range(7)
)
# The translating word for |1_L> has support (3, 4, 5), with d3 = b1.
LOGICAL_INPUT = 3
PAULIS = ("X", "Y", "Z")
ENTANGLED_INPUT = np.array([1, 0, 0, 1j]) / np.sqrt(2)


def steane_encoder():
    """Map an arbitrary state on d3 and six zero ancillas to a Steane block."""
    encoder = QuantumCircuit(7, name="Encode")
    encoder.cx(LOGICAL_INPUT, 4)
    encoder.cx(LOGICAL_INPUT, 5)
    for pivot, support in enumerate(CHECKS):
        encoder.h(pivot)
        for target in support[1:]:
            encoder.cx(pivot, target)
    return encoder


def extract_and_recover(qc, data, ancilla, sx, sz):
    """Measure six stabilizers, then decode the syndromes into Pauli gates."""
    for check, support in enumerate(CHECKS):
        # Z-type checks detect the X component of a physical Pauli error.
        qc.reset(ancilla)
        for position in support:
            qc.cx(data[position], ancilla)
        qc.measure(ancilla, sx[check])

    for check, support in enumerate(CHECKS):
        # X-type checks detect the Z component of a physical Pauli error.
        qc.reset(ancilla)
        qc.h(ancilla)
        for position in support:
            qc.cx(ancilla, data[position])
        qc.h(ancilla)
        qc.measure(ancilla, sz[check])

    # Syndrome 000 requests no recovery. Each nonzero value selects one site.
    for position, syndrome in enumerate(SYNDROMES):
        with qc.if_test((sx, syndrome)):
            qc.x(data[position])
        with qc.if_test((sz, syndrome)):
            qc.z(data[position])


def build_circuit(amplitudes=ENTANGLED_INPUT, *, encoded=True,
                  error=None, position=None, verify=False):
    """Build the full teleportation circuit, optionally with a fault and a test.

    In an encoded run, position is in 0,...,6. In an unencoded control,
    the same specified Pauli acts on b1 and position is omitted.
    With verify=False, the protocol output remains on Bob's b1, b2 wires.
    With verify=True, the final out register measures the inverse-circuit check.
    """
    if error is not None and error not in PAULIS:
        raise ValueError("error must be X, Y, Z, or None")
    if encoded and error is not None:
        if not isinstance(position, (int, np.integer)) or not 0 <= position < 7:
            raise ValueError("an encoded error requires position in 0,...,6")
    elif position is not None:
        raise ValueError("position is only used for an encoded error")

    amplitudes = np.asarray(amplitudes, dtype=complex)
    norm = np.linalg.norm(amplitudes)
    if amplitudes.shape != (4,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("amplitudes must contain four finite, nonzero-norm values")
    prep = QuantumCircuit(2, name="Input preparation")
    prep.append(StatePreparation(amplitudes / norm), [0, 1])
    prep = transpile(prep, basis_gates=["u", "cx"], optimization_level=0)
    q = QuantumRegister(2, "q")
    a = QuantumRegister(2, "a")
    b = QuantumRegister(2, "b")
    qc = QuantumCircuit(q, a, b, name="CT teleportation")
    if encoded:
        extra = QuantumRegister(6, "steane")
        ancilla = QuantumRegister(1, "anc")
        qc.add_register(extra, ancilla)
        data = [*extra[:3], b[0], *extra[3:]]
    m = ClassicalRegister(4, "m")
    qc.add_register(m)
    if encoded:
        sx = ClassicalRegister(3, "sx")
        sz = ClassicalRegister(3, "sz")
        qc.add_register(sx, sz)
    if verify:
        out = ClassicalRegister(2, "out")
        qc.add_register(out)

    # Offline: prepare two Bell pairs and imprint CT on Bob's resource halves.
    qc.h(a)
    qc.cx(a, b)
    qc.cp(np.pi / 4, b[0], b[1])
    if encoded:
        encoder = steane_encoder()
        qc.compose(encoder, qubits=data, inplace=True)
        if error is not None:
            getattr(qc, error.lower())(data[position])
    elif error is not None:
        getattr(qc, error.lower())(b[0])

    # Alice: Qiskit takes the least-significant qubit first in StatePreparation.
    qc.compose(prep, qubits=[q[1], q[0]], inplace=True)
    for i in range(2):
        qc.cx(q[i], a[i])
        qc.h(q[i])
        qc.measure(q[i], m[2 * i])      # s_i, in m order s1,t1,s2,t2
        qc.measure(a[i], m[2 * i + 1])  # t_i

    # Bob: extract the error syndrome, recover, decode back onto b1.
    if encoded:
        extract_and_recover(qc, data, ancilla[0], sx, sz)
        qc.compose(encoder.inverse(), qubits=data, inplace=True)

    # Bob: original CT-teleportation feedforward using Alice's four bits.
    for i in range(2):
        with qc.if_test((m[2 * i + 1], 1)):
            qc.x(b[i])
            qc.cp(np.pi / 2, b[0], b[1])
            qc.tdg(b[1 - i])
    for i in range(2):
        with qc.if_test((m[2 * i], 1)):
            qc.z(b[i])

    if verify:
        # Return to |00> exactly when the output agrees with CT|input>.
        qc.cp(-np.pi / 4, b[0], b[1])
        qc.compose(prep.inverse(), qubits=[b[1], b[0]], inplace=True)
        qc.measure([b[1], b[0]], out)
    return qc


def verify_circuits(shots):
    """Run the clean baselines and every single-site X/Y/Z fault in Aer."""
    from qiskit_aer import AerSimulator

    cases = [(False, None, None)]
    cases += [(False, error, None) for error in PAULIS]
    cases += [(True, None, None)]
    cases += [(True, error, position) for error in PAULIS for position in range(7)]
    circuits = [
        build_circuit(encoded=encoded, error=error, position=position, verify=True)
        for encoded, error, position in cases
    ]
    simulator = AerSimulator(method="statevector", max_parallel_threads=4)
    compiled = transpile(circuits, simulator, optimization_level=0, num_processes=1)
    result = simulator.run(compiled, shots=shots, seed_simulator=191).result()
    if not result.success:
        raise RuntimeError(result.status)

    print(f"{'case':<18} {'sx':>3} {'sz':>3} {'00/shots':>10} {'Bell branches':>13}")
    for index, (encoded, error, position) in enumerate(cases):
        counts = result.get_counts(index).int_outcomes()
        # Registers were allocated from low to high bits: m, [sx, sz], out.
        out_offset = 10 if encoded else 4
        n00 = sum(count for key, count in counts.items() if key >> out_offset == 0)
        branches = len({key & 0b1111 for key in counts})
        location = "clean"
        if error is not None:
            site = f"d{position}" if encoded else "b1"
            location = f"{error}@{site}"
        label = f"{'Steane' if encoded else 'Bare'} {location}"
        expected_n00 = shots if encoded or error is None else 0
        if sum(counts.values()) != shots or n00 != expected_n00:
            raise AssertionError(f"{label}: expected {expected_n00}/{shots}, got {n00}/{shots}")
        if encoded:
            observed = Counter()
            for key, count in counts.items():
                observed[((key >> 4) & 0b111, (key >> 7) & 0b111)] += count
            syndrome = SYNDROMES[position] if error is not None else 0
            sx = syndrome if error in ("X", "Y") else 0
            sz = syndrome if error in ("Z", "Y") else 0
            if observed != {(sx, sz): shots}:
                raise AssertionError(f"{label}: expected {(sx, sz)}, got {observed}")
            sx_text, sz_text = f"{sx:03b}", f"{sz:03b}"
        else:
            sx_text = sz_text = "-"
        print(f"{label:<18} {sx_text:>3} {sz_text:>3} {n00:>4}/{shots:<5} {branches:>13}")
    print(f"Passed {len(cases)} circuits, including all 21 encoded single-Pauli faults.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=256, help="shots per test circuit")
    parser.add_argument("--draw", action="store_true", help="print one full corrected circuit")
    args = parser.parse_args()
    if args.draw:
        circuit = build_circuit(error="Y", position=LOGICAL_INPUT, verify=True)
        print(circuit.draw("text", fold=120, cregbundle=False))
    elif args.shots > 0:
        verify_circuits(args.shots)
    else:
        parser.error("--shots must be positive")


if __name__ == "__main__":
    main()
