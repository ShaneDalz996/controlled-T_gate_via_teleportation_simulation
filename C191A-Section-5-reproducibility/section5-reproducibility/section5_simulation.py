"""Section 5: Does Steane recovery help controlled-T teleportation?

Start here. Run "python section5_simulation.py" to read the report's results
from the saved data. The summary works with Python alone.

Experiment                    What we test / what to expect
----------------------------  ------------------------------------------------
36-case benchmark            Inject a single Pauli fault at six stages.
                              Unencoded passes 2/36 cases, Steane passes 20/36.
Part 1: Fixed single faults   Try one X or Z at selected points on Bob's wire.
                              X during the wait, |++>: 72.9% -> 100% with Steane.
Part 2: Matched single faults Try X and Z at each of 45 corresponding sites.
                              Mean success: 41.35% -> 52.46% for |++>,
                              22.22% -> 40.00% for (|00> + i|11>)/sqrt(2).
Part 3: Two storage faults    Place two faults while Bob waits for Alice.
                              XX in one block leaves a logical X (72.9% for
                              |++>, 0% for the Bell input). The other two
                              tested pairs are corrected.

To simulate again, install requirements.txt and run with "--rerun all".
Use "--rerun part2" (or baseline, part1, part3) for just one experiment.
Part 1 and Part 2 save fresh CSVs and logs under rerun/. See README.md.
"""

import argparse
import csv
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "analysis" / "steane_faults"
CHECKS = ROOT / "checks"
RERUN = ROOT / "rerun"

EXPERIMENTS = {
    "baseline": (
        (ROOT / "Overleaf" / "steane_ct_fault_comparison.py",),
        (CHECKS / "verify_alice_post_bell.py",),
    ),
    "part1": ((STUDY / "part1_fixed_faults.py", "--out", RERUN / "part1"),),
    "part2": ((STUDY / "part2_paired" / "paired_study.py", "--out", RERUN / "part2"),),
    "part3": ((CHECKS / "verify_part3_examples.py", STUDY),),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def print_saved_results():
    print("SECTION 5 | Saved results for controlled-T teleportation")
    bench = (CHECKS / "paired-fault-rerun.txt").read_text(encoding="utf-8-sig")
    header = "stage,trial_count,bare_pass,steane_pass,corrected_by_steane"
    stage_rows = bench.split(header, 1)[1].strip().splitlines()[:6]
    rows = list(csv.DictReader(stage_rows, fieldnames=header.split(",")))
    total = sum(int(row["trial_count"]) for row in rows)
    bare = sum(int(row["bare_pass"]) for row in rows)
    steane = sum(int(row["steane_pass"]) for row in rows)
    print(f"\n36-case benchmark | Unencoded {bare}/{total}, Steane {steane}/{total}")

    print("\nPart 1 | Fixed single faults")
    print("Each pair is unencoded -> Steane. Bell = (|00> + i|11>)/sqrt(2).")
    fixed = read_csv(STUDY / "results" / "part1" / "part1_fixed_faults.csv")
    rates = {(row["case"], row["pauli"], row["version"]): row for row in fixed}
    cases = (
        ("B1", "X", "X before resource CT"),
        ("B4", "X", "X during Bob's wait"),
        ("B4", "Z", "Z during Bob's wait"),
        ("B5", "X", "X before feedforward"),
    )
    for case, pauli, location in cases:
        bare, steane = (rates[case, pauli, arm] for arm in ("unencoded", "steane"))
        print(f"  {location:24} |++> {float(bare['P_++']):.1%} -> {float(steane['P_++']):.1%}"
              f"   Bell {float(bare['P_ent']):.1%} -> {float(steane['P_ent']):.1%}")

    print("\nPart 2 | Matched single faults, mean success (90 cases per input)")
    paired = read_csv(STUDY / "part2_paired" / "results" / "paired_summary.csv")
    for row in paired:
        if row["rule"].startswith("main:"):
            bare = float(row["unencoded_mean"])
            steane = float(row["steane_mean"])
            print(f"  {row['input']:24} {bare:.2%} -> {steane:.2%}")

    print("\nPart 3 | Two faults during Bob's wait, Steane circuit")
    print(f"  {'Fault pair':24} {'Residual (b1, b2)':20} {'|++>':>7} {'Bell':>7}")
    saved_pairs = (CHECKS / "part3-selected-results.txt").read_text(encoding="utf-8-sig")
    for row in saved_pairs.splitlines():
        details, plus, bell = row.rsplit(", ", 2)
        faults, residual = details.split(", residuals=")
        label = faults.split(", ", 1)[0]
        plus_rate = float(plus.split("=")[1])
        bell_rate = float(bell.split("=")[1])
        print(f"  {label:24} {residual:20} {plus_rate:7.1%} {bell_rate:7.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rerun", choices=("all", *EXPERIMENTS), metavar="EXPERIMENT",
        help="run all, baseline, part1, part2, or part3; default: read saved results",
    )
    args = parser.parse_args()
    if args.rerun is None:
        print_saved_results()
        return

    selected = EXPERIMENTS if args.rerun == "all" else (args.rerun,)
    for experiment in selected:
        print(f"\n=== {experiment} ===", flush=True)
        for command in EXPERIMENTS[experiment]:
            # Saved input tables are UTF-8, including on Windows with another default encoding.
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", *map(str, command)], cwd=ROOT)
            if result.returncode:
                raise SystemExit(result.returncode)
    print("\nRequested reruns completed. Part 1 and Part 2 reruns write to rerun/.")


if __name__ == "__main__":
    main()

