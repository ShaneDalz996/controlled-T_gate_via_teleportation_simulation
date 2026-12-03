"""Evaluate three specified storage cases using the existing Part 3 model."""
from pathlib import Path
import sys

study = Path(sys.argv[1])
sys.path.insert(0, str(study))

from part3_multi_faults import storage_locations
import circuit_model as model

locations = storage_locations("steane")
states = {"++": [1, 1, 1, 1], "phase Bell": [1, 0, 0, 1j]}
single_x = (locations["b1"][0], "X")
cases = [
    ("same block XX", (locations["b1"][1], "X"), (0.7285533905932737, 0)),
    ("different blocks XX", (locations["b2"][1], "X"), (1, 1)),
    ("same block XZ", (locations["b1"][1], "Z"), (1, 1)),
]
for name, second, expected in cases:
    faults = [single_x, second]
    maps, _ = model.evaluate(faults)
    residuals = model.frame_run(faults)[2]
    outcome = [model.input_pass_probability(maps, state) for state in states.values()]
    assert all(abs(actual - target) < 1e-12 for actual, target in zip(outcome, expected))
    print(f"{name}, {single_x[0].wire} {single_x[1]}, {second[0].wire} {second[1]},"
          f" residuals={residuals}, ++={outcome[0]:.9f}, phase Bell={outcome[1]:.9f}")
