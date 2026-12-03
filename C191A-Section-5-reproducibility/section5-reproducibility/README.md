# Section 5 reproducibility files

This folder accompanies Section 5 (Steane error correction) of the C191A
controlled-`T` teleportation final report. It contains the group’s circuit
implementation, the Claude-assisted fault studies, and the scripts and saved
results used to check the reported figures and numbers.

## Start here

Open `section5_simulation.py` for a short description of each experiment and
the expected results. To print the report's summary from the saved files,
run this command without installing simulator dependencies.

```sh
python section5_simulation.py
```

To rerun the simulations, use Python 3.13 or 3.14. The saved paired run used
Python 3.13.18, Qiskit 2.6.2, Aer 0.18.4, and NumPy 2.5.3.

```sh
python -m pip install -r requirements.txt
python section5_simulation.py --rerun all
```

Use `--rerun baseline`, `--rerun part1`, `--rerun part2`, or `--rerun part3`
to reproduce an individual result. Parts 1 and 2 write fresh CSV files and
logs under `rerun/`. Their saved results remain available for the summary.
The per-experiment commands below are available for more detailed work.
Some shared modules also contain functions for exploratory simulations.


## What to run

| Report result | Command |
| --- | --- |
| Six-stage benchmark, 36 paired cases | `python Overleaf/steane_ct_fault_comparison.py` |
| Alice's post-Bell recovery, 256-shot comparison | `python checks/verify_alice_post_bell.py` |
| Part 1, fixed single faults | `python analysis/steane_faults/part1_fixed_faults.py` |
| Part 2, 45 matched markers, both inputs | `python -X utf8 analysis/steane_faults/part2_paired/paired_study.py` |
| Part 3, the three reported storage examples | `python checks/verify_part3_examples.py analysis/steane_faults` |

The six-stage benchmark checks the channel with reference Bell pairs (256
shots per trial, success outcome `0000`). Its baseline script evaluates
Alice with a single-block probe. The second command checks the six Alice
faults through the transversal Bell gates in the reported circuit and also
checks the extra post-Bell X example. The probe sanity checks can also be run with
`python analysis/steane_faults/check_pair_probe.py`. See the saved benchmark output in
`checks/paired-fault-rerun.txt`. The extra X corresponds to an output pass rate
of 256/256 in the Steane case and 0/256 in the unencoded case, as reported in
the paper.

Parts 1–3 use the probability of the ideal Bob output for each chosen input.
The simulator checks this by applying the inverse ideal controlled-`T` and
the inverse input preparation before measuring `00`. For Part 2, the main
statistic conditions on the gate running when a fault follows a conditional
correction. The raw results also keep the statistic over all Bell branches.
These matched injections test a controlled fault set, with ideal operations
elsewhere.

## Check saved numbers and rebuild figures

```sh
python checks/verify_part2_paired_results.py analysis/steane_faults/part2_paired/results
python checks/verify_part3_examples.py analysis/steane_faults
python checks/plot_part1_examples.py analysis/steane_faults/results/part1/part1_fixed_faults.csv figures/part1-fixed-fault-examples.pdf
```

Part 1's original CSV contains additional input and location controls. The
plot script selects the two inputs and four cases used in the paper.
Part 2 stores position and wire mappings, exact branch probabilities, sampled
counts and probe results. The saved Part 2 summary can also be regenerated
from these CSV files with the command below. The Part 3 check calculates
residual logical errors and the exact success probabilities for the three
reported pairs.

```sh
python -X utf8 analysis/steane_faults/part2_paired/make_paired_outputs.py
```

Part 1 and Part 2 accept `--out` to keep a simulation rerun separate from
the saved CSV files. Part 2 uses the supplied `marker_mapping.csv`. To
rebuild that mapping from the circuit figure, install `pdfplumber` and
run `python -X utf8 analysis/steane_faults/part2_paired/extract_markers.py`.
Redrawing the numbered preview also uses optional `pdf2image` and Poppler.

## Expected report values

- Six-stage benchmark, unencoded 2/36 pass, Steane 20/36 pass.
- Part 1, an X during Bob’s wait gives 72.9% on the unencoded `|++>` input
  and 100% with Steane recovery.
- Part 2, 90 matched X/Z injections per input. The mean success rates
  are 41.35% to 52.46% on `|++>` and 22.22% to 40.00% on the input
  `(|00> + i|11>)/sqrt(2)`, from unencoded to Steane.
- Part 3, two X faults in one block leave a logical X, with success
  rates 72.9% and 0%. Two X faults in different blocks and an X and a Z
  in one block are both corrected in the simulated examples.


For portability, the Part 2 sampling check floors the computed binomial
variance at zero before taking the square root. This handles roundoff at
probability zero or one. The exact probabilities and saved CSV files remain
as recorded.
