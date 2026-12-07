<div align="center">

# TCM-Combination

**Exact and evolutionary multi-objective selection of minimal compound combinations from herbal formulas**

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Solver](https://img.shields.io/badge/exact%20solver-SCIP%2010-orange)
![Instances](https://img.shields.io/badge/benchmark-29%20instances-lightgrey)
![Reproducible](https://img.shields.io/badge/runs-bit--for--bit%20reproducible-brightgreen)

[Features](#features) •
[Installation](#installation) •
[Quick start](#quick-start) •
[Usage](#usage) •
[Instances](#instances) •
[Data](#data) •
[Reproducing the recorded runs](#reproducing-the-recorded-runs) •
[License](#license)

</div>

---

Which few compounds of a herbal formula cover the disease target genes best, at the lowest toxicity? **TCM-Combination** answers this as a three-objective sparse 0-1 problem (efficacy, number of compounds, toxicity) and solves it both exactly and with evolutionary search. It ships with 29 real-world instances for chronic obstructive pulmonary disease (COPD), eight formula pools, their merged pool, and twenty random sub-pools, together with the records of the exact method and the reference sets for three size limits, so it doubles as a benchmark for sparse multi-objective optimization with pairwise interactions.

## Features

- **Three-objective model** of efficacy, size, and toxicity, with optional pairwise terms for interactome complementarity and cytochrome P450 co-inhibition, and a configurable size limit K.
- **Exact solver**: augmented epsilon-constraint method (AUGMECON2) on top of SCIP, one process per size limit.
- **Six MOEAs and random search** in pure NumPy: SPEA2, NSGA-II, NSGA-III, SparseEA, MOEA/PSL, and PM-MOEA, with budget-charged greedy initial solutions.
- **Indicators**: exact 3-D hypervolume and IGD+, scored against reference sets and, where available, complete exact fronts.
- **Network-pharmacology baselines**: degree ranking and cumulative contribution.
- **Benchmark data**: 29 instances, 121 records of the exact method with the solving time of every model, 121 reference sets, and the statistical comparisons, each binary file with a CSV twin and a codebook.
- **Reproducible**: the random seed is a fixed function of instance, `lam`, budget, run index, and size limit, so the recorded runs are regenerated bit for bit.

## Installation

```bash
git clone https://github.com/SunHub2007/TCM-Combination.git
cd TCM-Combination
pip install -r requirements.txt
```

Requirements: Python 3.9 or later and NumPy. PySCIPOpt with SCIP is needed only for the exact method (`scripts/run_exact.py`); the recorded fronts were computed with SCIP 10.0 and PySCIPOpt 6.3.0.

## Quick start

Run SPEA2 once on Sanzi Yangqin decoction (instance `F7`) with `lam = 1` and 20,000 evaluations, then score the run:

```bash
python scripts/run_moea.py --instance F7 --lam 1 --alg SPEA2 --budget 20000 --run 0
python scripts/evaluate.py results/moea/F7/lam1/SPEA2/B20000
```

Output:

```
results/moea/F7/lam1/SPEA2/B20000/r00.npz: 100 feasible solutions, 20095 evaluations, 1.2 s
run   relative HV   HV ratio      IGD+
r00       0.9950     0.9951    0.0055
```

`relative HV` is the hypervolume of the run divided by that of the reference set, `HV ratio` the hypervolume divided by that of the complete exact front (shown only where the exact front is complete), and `IGD+` the inverted generational distance plus to the reference set. Run times depend on the machine.

## Usage

### Evolutionary algorithms

```bash
python scripts/run_moea.py --instance <name> --lam <0|0.5|1> --alg <algorithm> --budget <evaluations> --run <0-29>
```

| Option | Values |
|---|---|
| `--instance` | `F1`-`F8`, `ALL`, `ALL_n40_r0`-`ALL_n40_r9`, `ALL_n60_r0`-`ALL_n60_r9` (see [Instances](#instances)) |
| `--alg` | `SPEA2`, `NSGA-II`, `NSGA-III`, `SparseEA`, `MOEA/PSL`, `PM-MOEA`, `Random` |
| `--budget` | 2000, 5000, 10000, 20000 |
| `--k-max` | size limit K, default 10 (the recorded runs also use 5 and 15) |
| `--no-greedy` | start without greedy initial solutions (folder suffix `_noseed`) |
| `--no-exposure` | set every exposure weight to 1 (folder suffix `_noexp`) |
| `--out` | output folder, default `results/moea`, or `results/moea_K<K>` for another size limit |

Each run is saved as `<out>/<instance>/lam<lam>/<algorithm>/B<budget>/r<run>.npz` with the final population (`objs`, `decs`, `cons`), the number of evaluations, the wall-clock and processor time, the evaluations spent on greedy initial solutions, and the seed. Score runs with another size limit by passing the same `--k-max` to `scripts/evaluate.py`.

### Exact method

```bash
python scripts/run_exact.py --instance F7 --lam 0
```

The size limits k = 1, ..., K are solved in K parallel processes. The defaults are the limits of the recorded fronts: 3600 s per model (`--time-per-model`) and 14400 s per size limit (`--time-per-k`); `--k-max` sets K. The front of a size limit is complete when every model of its sequence reaches the relative gap of 1e-4 within these limits. The result is written to `results/exact/<instance>_lam<lam>.json` (with the suffix `_K<K>` for a size limit other than 10).

### Greedy rules of network pharmacology

```bash
python scripts/run_greedy.py --instance F4 --lam 1
```

Output (abridged):

```
Degree ranking
   k        f1        f3
   1   -0.0757    0.6093
   2   -0.1309    0.6166
   ...
  10   -0.4014    0.8132
Cumulative contribution
   k        f1        f3
   1   -0.0757    0.6093
   2   -0.1241    0.6170
   ...
  10   -0.9883    0.8196
Compounds needed by cumulative contribution for 90% coverage: 22
```

### Python API

```python
from tcmsel import problem, runner

inst = problem.load('F4')                       # candidate pool of an instance
res = runner.run('F4', 0.5, 'SparseEA', 20000, 0)
print(res['objs'][:5])                          # f1, f2, f3 of the first five solutions
idx = problem.subpool_indices(40, 3, inst.N)    # redraw the compounds of a sub-pool from a pool of inst.N compounds
```

## Problem

For a candidate pool of N compounds, a combination is a 0-1 vector x with S = {i : x_i = 1} and 1 <= |S| <= K (K = 10 unless stated otherwise). All three objectives are minimized:

```
f1 = -( sum_t w_t a_t(S) / sum_t w_t  +  lam * sum_{i<j in S} c_ij / Z_c ),   a_t(S) = 1 - exp(-sum_{i in S} e_i b_it)
f2 = |S|
f3 = max_{i in S} tau_i  +  lam * sum_{i<j in S} delta_ij / Z_delta
```

- `b_it` = 1 if compound i and target gene t form a known pair; `w_t` is the weight of target t; `e_i` the exposure weight (predicted oral bioavailability) of compound i.
- `c_ij` = 1 if compounds i and j are complementary in the human interactome (both close to the disease module, with separated target modules).
- `tau_i` is the predicted toxicity of compound i and `delta_ij` the cytochrome P450 co-inhibition of the pair.
- `Z_c = Z_delta = K(K-1)/2` (45 for K = 10) normalize the pairwise terms, and `lam` (0, 0.5, or 1) weights them. With `lam = 0`, `-f1` is a weighted coverage function, monotone and submodular.

## Methods

1. **Exact method.** The augmented epsilon-constraint method (AUGMECON2) solves, for each size limit k, a sequence of mixed-integer models that maximize the efficacy with a bound on `f3`, tightened by 0.001 after each solution. The products x_i x_j are passed to SCIP as quadratic terms. Each model has a relative optimality gap of 1e-4 and a time limit of 3600 s, and each size limit a limit of 14400 s.
2. **Evolutionary algorithms.** SPEA2, NSGA-II, NSGA-III, SparseEA, MOEA/PSL, PM-MOEA, and random search, with a population of 100 (91 for NSGA-III), binary coding, and constraint handling that ranks infeasible solutions behind feasible ones. The initial population of every MOEA (not of random search) contains greedy solutions, the prefixes of a sequence that adds one compound at a time; the evaluations of this greedy pass are charged to the budget, and the pass stops before its cost would exceed 10% of the budget. The single-compound evaluations with which SparseEA scores the variables are also charged to the budget.
3. **Greedy rules.** Degree ranking orders the compounds by their number of disease targets (ties: exposure weight). Cumulative contribution adds at each step the compound that covers the most targets not yet covered. The first k compounds of each order, k = 1, ..., 10, are evaluated.
4. **Indicators.** Objectives are normalized with the ideal and nadir points of the reference set; the hypervolume is computed exactly with the reference point (1 + 1/12)(1, 1, 1).
5. **Statistics.** Two-sided Wilcoxon rank-sum tests of every method against the best MOEA with Holm correction over the comparisons of an instance, the Vargha-Delaney effect size A12, and the Friedman test with the Iman-Davenport correction and the Nemenyi critical difference over instances.

## Instances

N is the number of candidate compounds, T the number of disease target genes with a known pair, and k_c the largest size limit up to which the exact front is complete (k_c = K: complete front).

| Instance | Formula | N | T | k_c, K = 10 (lam = 0 / 0.5 / 1) | k_c, K = 5 | k_c, K = 15 |
|---|---|---:|---:|---|---|---|
| F1 | Bufei decoction | 79 | 61 | 10 / 5 / 4 | 5 / 4 / 4 | 15 / 7 / 5 |
| F2 | Xiaoqinglong decoction | 102 | 68 | 10 / 3 / 3 | 5 / 3 / 3 | 15 / 4 / 3 |
| F3 | Suzi Jiangqi decoction | 115 | 64 | 10 / 3 / 3 | 5 / 3 / 3 | 15 / 4 / 3 |
| F4 | Dingchuan decoction | 121 | 67 | 10 / 3 / 2 | 5 / 2 / 2 | 15 / 4 / 3 |
| F5 | Yupingfeng powder | 56 | 47 | 10 / 7 / 6 | 5 / 5 / 5 | 15 / 9 / 7 |
| F6 | Maxing Shigan decoction | 64 | 52 | 10 / 8 / 6 | 5 / 5 / 5 | 15 / 12 / 9 |
| F7 | Sanzi Yangqin decoction | 34 | 39 | 10 / 10 / 10 | 5 / 5 / 5 | 15 / 15 / 15 |
| F8 | Erchen decoction | 83 | 63 | 10 / 4 / 3 | 5 / 3 / 3 | 15 / 5 / 4 |
| ALL | merged pool of F1-F8 | 189 | 85 | 10 / 2 / 2 | 5 / 2 / 2 | 15 / 2 / 2 |

The sub-pools `ALL_n<n>_r<r>` (n = 40 and 60, r = 0, ..., 9) are random subsets of the merged pool, drawn without replacement by NumPy's default generator (PCG64) with the seed 7,700,000 + 100 n + r (`tcmsel.problem.subpool_indices`); a sub-pool keeps the targets that at least one of its compounds hits (T = 33 to 46 for n = 40 and 43 to 58 for n = 60). They were solved with `lam` = 0.5 and 1 and K = 10. With `lam` = 0.5, the fronts of `ALL_n40_r2`, `ALL_n40_r8`, and `ALL_n60_r2` are complete; the other sub-pool fronts are complete up to k_c = 4 to 9.

## Data

### Sources

All input data are third-party and public; the derived instances are included in `data/`.

- Compounds of the herbs and compound-target activities: NPASS, 2026 update (https://bidd.group/NPASS/), and CMAUP, 2024 update (https://bidd.group/CMAUP/). A compound-target pair is known when an activity value (Ki, Kd, IC50, or EC50) of at most 10 uM is reported.
- Disease target genes and their weights: Open Targets Platform, release 26.09 (https://platform.opentargets.org/), disease MONDO_0005002 (COPD); the weight of a gene is the larger of its clinical and animal-model association scores, and genes with a weight of at least 0.1 are kept.
- Oral bioavailability, toxicity, and CYP inhibition: predictions of ADMET-AI 2.0.1 (https://github.com/swansonk14/admet_ai).
- Network distances: the human interactome of Cheng et al. (2019), Supplementary Data 1 of https://doi.org/10.1038/s41467-019-09186-x.
- Herbs of the formulas and their botanical sources: Chinese Pharmacopoeia (2020 edition).

The terms of use of each source apply to the data derived from it.

### Files

Files for a size limit other than 10 carry the suffix `_K5` or `_K15`.

**Instances** (`data/instances/<name>.npz`):

| Key | Shape | Meaning |
|---|---|---|
| `ik14` | N | first 14 characters of the standard InChIKey of each compound |
| `targets` | T | Ensembl gene identifiers of the disease targets with a known pair |
| `B` | N x T | 1 if the compound and the target form a known pair |
| `w` | T | target weights |
| `e` | N | exposure weights (predicted probability of an oral bioavailability above 20%) |
| `tox` | N | toxicity of each compound |
| `CE` | N x N | 1 if two compounds are complementary in the interactome |
| `DDI` | N x N | CYP co-inhibition of two compounds |
| `Z_ce`, `Z_ddi` | scalar | normalizing constants of the pairwise terms for K = 10 (45) |
| `z` | N | z-score of the closest distance of each compound to the disease module; NaN when none of the protein targets of the compound lies in the interactome |

**Exact method** (`data/exact/<name>_lam<lam>[_K<K>].csv`): every model solved for the size limits k = 1 to K, in the order of solving, with its bound on `f3`, status, relative gap, solving time, objective values, and the indices of the selected compounds. The models of a size limit run one after another, so the cumulative solving time gives the elapsed time at which each point became available. `data/exact/summary.csv` gives, for each instance, `lam`, and K, whether the front is complete, `k_c`, the elapsed and processor time, and the hypervolume of the exact points relative to the reference set.

**Reference sets** (`data/reference_sets/<name>_lam<lam>[_K<K>].npz`): non-dominated points `F`, their combinations `X`, the ideal and nadir points `lo` and `hi` used for normalization, and a flag `from_exact` for points found by the exact method. A reference set is the non-dominated union of the points returned by the exact method, the final populations of all recorded MOEA and random-search runs with the same size limit (including the `--no-greedy` runs), and, for K = 10 and the formula pools and merged pool, the combinations of the two greedy rules.

**Statistical tests** (`data/statistics/`): `pairwise_tests.csv` compares the hypervolume of every method with that of the best MOEA on each formula pool, budget, and size limit (medians, A12, Wilcoxon p-value, Holm-adjusted p-value, and the verdict `+`, `-`, or `=`); `friedman_tests.csv` gives the Friedman and Iman-Davenport statistics, the Nemenyi critical difference, and the mean ranks. The instance set `lam>0` contains F1-F8 with `lam` = 0.5 and 1, and `lam0` F1-F8 with `lam` = 0.

**CSV versions** (`data/csv/instances.zip`, `data/csv/reference_sets.zip`): the same content as the `.npz` files in text form. Unzip both archives in `data/csv/` to obtain the folders named in `CODEBOOK.csv`. Every value equals the value in the corresponding `.npz` file (missing `z` values are empty cells). The code reads the `.npz` files.

**Codebook** (`CODEBOOK.csv`): every variable of the data files with its type, unit or range, and the meaning of each numerical or symbolic code.

## Reproducing the recorded runs

The recorded experiments cover

| Runs | Instances | Methods | `lam` | Budgets | K |
|---|---|---|---|---|---|
| main comparison | F1-F8 | all seven | 0, 0.5, 1 | 2000, 5000, 10000, 20000 | 10 |
| main comparison | ALL | all seven | 0, 0.5, 1 | 20000 | 10 |
| sub-pools | 20 sub-pools | all seven | 0.5, 1 | 20000 | 10 |
| without greedy initial solutions (`--no-greedy`) | F1-F8 | NSGA-II | 0, 0.5, 1 | 2000, 5000, 10000, 20000 | 10 |
| exposure weights set to 1 (`--no-exposure`) | F1-F8 | all seven | 0.5, 1 | 20000 | 10 |
| size limit (`--k-max 5`, `--k-max 15`) | F1-F8, ALL | all seven | 0, 0.5, 1 | 20000 | 5, 15 |

with runs 0 to 29 for every combination. Each of them is regenerated exactly by

```bash
python scripts/run_moea.py --instance <name> --lam <lam> --alg <algorithm> --budget <budget> --run <run> [--k-max <K>] [--no-greedy] [--no-exposure]
```

Without the pairwise terms (`lam = 0`) the exact fronts of all instances are complete for every size limit, within 3 s. With them and K = 10, the fronts of F7 and of three sub-pools are complete; with K = 5, those of F5, F6, and F7; with K = 15, that of F7.

## Repository structure

```
tcmsel/
  problem.py        problem definition, size limit, instance loader, and sub-pool draw
  exact.py          augmented epsilon-constraint method with SCIP
  core.py           budgeted evaluation and population container
  operators.py      sorting, selection, and variation operators
  algorithms/       SPEA2, NSGA-II, NSGA-III, SparseEA, MOEA/PSL, PM-MOEA, random search
  greedy.py         degree ranking and cumulative contribution
  indicators.py     non-dominated filter, exact 3-D hypervolume, IGD+
  runner.py         one MOEA run with greedy initial solutions, and the seeds of the recorded runs
scripts/
  run_moea.py       run one algorithm on one instance
  run_exact.py      compute the Pareto front with the exact method
  run_greedy.py     evaluate the two greedy rules
  evaluate.py       relative HV, HV ratio, and IGD+ of saved runs
data/
  instances/        29 problem instances
  exact/            records of the exact method, and a summary
  reference_sets/   reference sets used for the indicators
  statistics/       results of the statistical tests
  csv/              CSV versions of the instances and reference sets (two zip archives)
CODEBOOK.csv        meaning of every variable and code in data/
```

## Notes

- The recorded runs were produced with a single thread per process (`OMP_NUM_THREADS=1`). Other NumPy builds or BLAS libraries can change the last bits of floating-point sums and therefore the course of a run.
- `run_exact.py` uses K processes; the time limits are wall-clock limits, so the points returned for an incomplete front depend on the speed of the machine.
- The merged pool `ALL` and its sub-pools are sets of candidate compounds, not prescriptions.

## Contributing

Bug reports, questions, and pull requests are welcome. Please open an issue first for larger changes, and describe in a pull request what it changes and how it was tested.

## Acknowledgements

This code builds on the following methods and data sources:

- Mavrotas G, Florios K. An improved version of the augmented epsilon-constraint method (AUGMECON2) for finding the exact Pareto set in multi-objective integer programming problems. Applied Mathematics and Computation 2013;219:9652-9669. https://doi.org/10.1016/j.amc.2013.03.002
- Achterberg T. SCIP: solving constraint integer programs. Mathematical Programming Computation 2009;1:1-41. https://doi.org/10.1007/s12532-008-0001-1
- Tian Y, Cheng R, Zhang X, Jin Y. PlatEMO: a MATLAB platform for evolutionary multi-objective optimization. IEEE Computational Intelligence Magazine 2017;12:73-87. https://doi.org/10.1109/MCI.2017.2742868
- Cheng F, Kovacs IA, Barabasi AL. Network-based prediction of drug combinations. Nature Communications 2019;10:1197. https://doi.org/10.1038/s41467-019-09186-x
- Swanson K, et al. ADMET-AI: a machine learning ADMET platform for evaluation of large-scale chemical libraries. Bioinformatics 2024;40:btae416. https://doi.org/10.1093/bioinformatics/btae416

## License

The code and data are released under the MIT License (see `LICENSE`). Data derived from third-party sources remain subject to the terms of those sources.
