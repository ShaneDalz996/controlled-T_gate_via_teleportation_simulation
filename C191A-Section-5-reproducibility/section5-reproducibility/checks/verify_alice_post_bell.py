"""Rerun the Section 5 Alice checks extracted from the independent v6 report audit."""
from pathlib import Path
import sys

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Overleaf"))
from steane_ct_fault_comparison import Trial, build_choi_test
from steane_ct_teleportation import LOGICAL_INPUT, extract_and_recover, steane_encoder


def run_circuit(circuit, shots, method):
    simulator = AerSimulator(method=method)
    compiled = transpile(circuit, simulator, optimization_level=0, seed_transpiler=191)
    return simulator.run(compiled, shots=shots, seed_simulator=191).result().get_counts()


def alice_pair_probe(side, pauli, site, inject_after_gates):
    q, a_reg = QuantumRegister(7, "q"), QuantumRegister(7, "a")
    ref, anc = QuantumRegister(2, "r"), QuantumRegister(2, "anc")
    qx, qz = ClassicalRegister(3, "qx"), ClassicalRegister(3, "qz")
    ax, az = ClassicalRegister(3, "ax"), ClassicalRegister(3, "az")
    out = ClassicalRegister(4, "out")
    circuit = QuantumCircuit(q, a_reg, ref, anc, qx, qz, ax, az, out)
    for index, data in enumerate((q, a_reg)):
        circuit.h(ref[index])
        circuit.cx(ref[index], data[LOGICAL_INPUT])
        circuit.compose(steane_encoder(), qubits=data, inplace=True)
    def inject():
        getattr(circuit, pauli.lower())((q, a_reg)[side][site])
    if not inject_after_gates:
        inject()
    circuit.cx(q, a_reg)
    circuit.h(q)
    if inject_after_gates:
        inject()
    extract_and_recover(circuit, q, anc[0], qx, qz)
    extract_and_recover(circuit, a_reg, anc[1], ax, az)
    for data in (q, a_reg):
        circuit.compose(steane_encoder().inverse(), qubits=data, inplace=True)
    circuit.h(q[LOGICAL_INPUT])
    circuit.cx(q[LOGICAL_INPUT], a_reg[LOGICAL_INPUT])
    for index, data in enumerate((q, a_reg)):
        circuit.cx(ref[index], data[LOGICAL_INPUT])
        circuit.h(ref[index])
        circuit.measure([ref[index], data[LOGICAL_INPUT]], [out[2*index], out[2*index+1]])
    return circuit

faults = [(1,"X",2), (0,"X",2), (0,"Y",6), (1,"Y",0), (1,"Z",5), (1,"Z",2)]
for side, pauli, site, flag in [(*fault, False) for fault in faults] + [(0,"X",3,True)]:
    counts = run_circuit(alice_pair_probe(side, pauli, site, flag), 256, "stabilizer")
    assert sum(counts.values()) == 256 and all(key.split()[0] == "0000" for key in counts)
    print("Section 5 current Alice physical pair:", "after gates" if flag else "before gates", ("q","a")[side], pauli, site, counts)

# Build the stated unencoded counterpart for the new X after Bell-basis gates.
bare = build_choi_test(Trial("alice_readout", "q1", "X", None), "X")
counts = run_circuit(bare, 256, "statevector")
passes = sum(value for key, value in counts.items() if key.split()[0] == "0000")
assert passes == 0
print("Section 5 unencoded post-Bell X control: 0/256")

