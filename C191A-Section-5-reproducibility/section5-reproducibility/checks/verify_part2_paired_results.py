"""Recompute the paired Part 2 results from branch-level probabilities."""
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
from statistics import fmean
import sys

results = Path(sys.argv[1])

def read(name):
    with (results / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

mapping = {row["marker"]: row["conditional_on"] for row in read("paired_mapping.csv")}
assert set(mapping) == {str(number) for number in range(1, 46)}
arm_names = ("unencoded", "steane")
bit_index = {"s1": 0, "t1": 1, "s2": 2, "t2": 3}
branches = defaultdict(dict)
for row in read("branch_probabilities.csv"):
    key = tuple(row[name] for name in ("input", "marker", "pauli", "version"))
    bell = row["bell_outcome_s1t1s2t2"]
    assert bell not in branches[key]
    branches[key][bell] = float(row["p_branch"]), float(row["p_branch_and_00"])

samples = Counter()
for row in read("raw_counts.csv"):
    key = tuple(row[name] for name in ("input", "marker", "pauli", "version"))
    samples[key] += int(row["count"])

arm_count = 2 * 45 * 2 * 2
assert len(branches) == len(samples) == arm_count and all(n == 4096 for n in samples.values())
all_bells = {"".join(bits) for bits in product("01", repeat=4)}
summary = defaultdict(list)
verified = set()
changed_sites = set()
protection = {}
for trial in read("paired_results.csv"):
    input_name, marker, pauli = (trial[name] for name in ("input", "marker", "pauli"))
    assert trial["conditional_on"] == mapping[marker]
    clause = mapping[marker].replace(" ", "")
    values = []
    for arm in arm_names:
        key = (input_name, marker, pauli, arm)
        sample = branches[key]
        assert set(sample) == all_bells and abs(sum(p for p, _ in sample.values()) - 1) < 1e-10
        assert key not in verified
        verified.add(key)
        if clause:
            bit, value = clause.split("=")
            selected = [counts for bell, counts in sample.items() if bell[bit_index[bit]] == value]
            assert len(selected) == 8
        else:
            selected = list(sample.values())
        passing = sum(joint for _, joint in selected) / sum(p for p, _ in selected)
        ordinary = sum(joint for _, joint in sample.values())
        assert abs(passing - float(trial[f"{arm}_success"])) < 6e-7
        assert abs(ordinary - float(trial[f"{arm}_pass_all_branches"])) < 6e-7
        values.append(passing)
    summary[input_name].append(values)
    protection[input_name, int(marker), pauli] = values[1]
    if abs(values[1] - values[0]) > 1e-8:
        changed_sites.add(int(marker))

assert set(branches) == set(samples) == verified
expected_counts = {"++": (10, 80, 0), "ent": (16, 74, 0)}
assert set(summary) == set(expected_counts)
assert changed_sites == {2, 3, 5, 6, 7, 9, 10, 12, 13, 14, 16, 30}
assert all(abs(protection[current_input, site, pauli] - 1) < 1e-8
           for current_input in summary for site in changed_sites for pauli in "XZ")
for input_name, series in summary.items():
    assert len(series) == 90
    bare, steane = (100 * fmean(column) for column in zip(*series))
    gains = [b - a for a, b in series]
    counts = (sum(gain > 1e-8 for gain in gains), sum(abs(gain) < 1e-8 for gain in gains),
              sum(gain < -1e-8 for gain in gains))
    assert expected_counts[input_name] == counts
    print(f"{input_name}: unencoded {bare:.6f}%, Steane {steane:.6f}%, +{steane - bare:.6f} pp, "
          f"better / same / worse {counts}")
print(f"Verified {len(verified)} arms, 16 Bell outcomes and 4096 sampled shots each.")
print("Sites with any difference:", " ".join(map(str, sorted(changed_sites))))
