# Measuring & predicting group reciprocity in higher-order interactions
This repository contains the code, processed datasets, and experiments for our study of reciprocity in directed higher-order interactions.

<img width="2094" height="751" alt="Same edges, different team reciprocity" src="https://github.com/user-attachments/assets/d7931889-c377-4e7c-af5f-a9176f3fdc66" />

We consider directed hyperedges of the form $(s,R)$,
where $s$ is the sender and $R$ is a set of recipients. The repository contains:

- support-based and multiplicity-aware group-reciprocity measures,
- a projection-preserving Markov-chain null model,
- an exponential model for varying group reciprocity while keeping the weighted graph projection fixed,
- temporal prediction experiments for future reciprocal interactions, and
- the processed results and scripts used to generate the paper figures.

All commands below should be run from the repository root.

## Repository structure

### `src/`

Core definitions and data-loading utilities.

| File | Description |
|---|---|
| `src/datasets.py` | Loads the communication and collaboration datasets used in the structural experiments. All loaders return timestamped events of the form `(sender, recipients, timestamp)`. |
| `src/dataset_statistics.py` | Computes dataset statistics after restricting to group interactions with $3\leq k\leq25$, including numbers of events, distinct hyperedges, teams, duplicate rates, and projected graph reciprocity. |
| `src/multihypergraph/multi_reciprocity.py` | Implements the multiplicity-aware any-, partial-, and all-member group reciprocity measures, along with binary and weighted graph reciprocity. |
| `src/multihypergraph/multi_beta.py` | Implements the local updates and recipient-swap operations used by the projection-preserving exponential model. |
| `src/support/support_reciprocity.py` | Implements support-based reciprocity measures|

### `experiments/`

Structural experiments and figure-generation scripts.

| File | Description |
|---|---|
| `experiments/final_chains.py` | Implements individual projection-preserving Markov chains. |
| `experiments/run_final.py` | Runs the structural experiments, including the $\beta=0$ null experiments and the $\beta$-sweep experiments. |
| `experiments/diagnose_final.py` | Reads completed chains, removes burn-in states, computes null summaries and sampling diagnostics, and writes summary CSV files. |
| `experiments/make_forest_fig.py` | Produces the observed-versus-null forest plots used for the null-separation analysis. |
| `experiments/make_beta_figure.py` | Produces the figures showing how reciprocity changes with the exponential-model parameter $\beta$. |
| `experiments/make_relaxation_final.py` | Produces chain-relaxation plots comparing chains initialized at the observed hypergraph and at a randomized state. |
| `experiments/make_main_outputs.py` | Produces null-separation tables and the supplementary absolute/relative separation plot. It also stores plotting constants shared by the other figure scripts. |

### `prediction/`

Temporal reciprocal-interaction prediction experiments.

| File or directory | Description |
|---|---|
| `prediction/code/link_pred_features.py` | Loads temporal prediction datasets and constructs graph and hypergraph features. Features for an event at time $t$ use only events with timestamps strictly smaller than $t$. |
| `prediction/code/link_prediction_utils.py` | Defines  labels, temporal train/validation/test and model utilities |
| `prediction/code/run_horizon_tables.py` | Runs the prediction experiments for specified datasets and horizons, fits logistic-regression and LightGBM models, performs bootstrap evaluation, and writes result tables. |
| `prediction/code/make_horizon_figure.py` | Produces the four-panel prediction-horizon figure from the saved result tables. |
| `prediction/split_50_20_30_tuned/` | Contains the stored results for the temporally ordered 50/20/30 train/validation/test experiments. |

### `data/`

Contains the processed event files used by the experiments. Dataset sources, citations, and construction details are documented in [`data/README.md`](data/README.md).

### `results/`

Contains the structural experiment results and generated figures.

| Directory | Description |
|---|---|
| `results/traces/` | Per-chain Markov-chain score tracking and metadata |
| `results/summaries/` | Null-distribution summaries, beta-sweep summaries, and sampling diagnostics |
| `results/figures/` | Figures generated from the stored traces and summary files. |

## Installation

The code requires Python 3.10 or later.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```
Install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
The main dependencies are NumPy, pandas, Matplotlib, PyArrow, scikit-learn, and LightGBM.

## Reproducing figures from the included results

These commands use the results already included in the repository and do not rerun the Markov chains.

### Observed versus null reciprocity

Generate the main forest plot:

```bash
python experiments/make_forest_fig.py
```

Generate separate three-measure plots:

```bash
python experiments/make_forest_fig.py --family multi
python experiments/make_forest_fig.py --family support
```

Generate the full appendix figure:

```bash
python experiments/make_forest_fig.py --appendix
```

### Beta-sweep figures

Multiplicity-aware model:

```bash
python experiments/make_beta_figure.py \
    --set multi \
    --max-sweeps 1000 \
    --all-filled
```

Support-based model:

```bash
python experiments/make_beta_figure.py \
    --set support_tilt \
    --max-sweeps 1000 \
    --all-filled
```

### Chain-tracking figures in appendix

Multiplicity-aware chains:

```bash
python experiments/make_relaxation_final.py --set multi
```

Support-based chains:

```bash
python experiments/make_relaxation_final.py --set support
```

### Prediction-horizon figures

LightGBM results:

```bash
python prediction/code/make_horizon_figure.py \
    --model LightGBM
```

Logistic-regression results:

```bash
python prediction/code/make_horizon_figure.py \
    --model LogReg
```

The figures are written to `results/figures/` by default.

## Rerunning the structural experiments

The structural analysis retains group interactions with team sizes $3\leq k\leq25$.
Timestamps are ignored in this analysis. Duplicate hyperedges are retained for the multiplicity-aware analysis and removed from the initial state for the support-based analysis.

### Experiment phases

`run_final.py` supports four phases:

| Phase | Experiment |
|---|---|
| `A` | Multiplicity-aware $\beta=0$ projection-preserving null experiment |
| `B` | Multiplicity-aware beta sweep |
| `D` | Support-based $\beta=0$ experiment with a deduplicated initial state |
| `T` | Support-based beta sweep with a deduplicated initial state |

For the $\beta=0$ experiments, each dataset is evaluated using six chains. Three begin at the observed hypergraph and three at independently randomized projection-preserving states.

For beta-sweep experiments, four chains are run for each dataset and beta value. Two begin at observed hypergraph and two at the randomized state. One sweep is defined as $ L=\sum_{e\in E}|R_e|$
recipient-swap proposals.

### Run all experiment phases

```bash
python experiments/run_final.py \
    --phase ABDT \
    --workers 8
```
This is computationally expensive. The default target is 1,000 sweeps per chain.

The runner stores results under `results/traces/`. If checkpoint files are present, incomplete chains resume automatically.

### Run only the null experiments

```bash
python experiments/run_final.py \
    --phase AD \
    --workers 8
```

### Run only the beta sweeps

```bash
python experiments/run_final.py \
    --phase BT \
    --workers 8
```

### Extend selected chains

For example, to extend all Enron $\beta=0$ multiplicity-aware chains to 1,600 sweeps:

```bash
python experiments/run_final.py \
    --phase A \
    --sweeps 1600 \
    --extend enron \
    --workers 6
```

To extend only the Enron $\beta=3$ chains:

```bash
python experiments/run_final.py \
    --phase B \
    --sweeps 1600 \
    --extend enron:3 \
    --workers 4
```

### Compute summaries and diagnostics

After completing the chains, run:

```bash
python experiments/diagnose_final.py \
    --traces results/traces \
    --summary-dir results/summaries \
    --burn 0.25 \
    --max-sweeps 1000 \
    --tag _s1000
```

This discards the first 25% of each truncated trace and writes:

- `results/summaries/chains_s1000.csv`;
- `results/summaries/diagnostics_s1000.csv`; and
- `results/summaries/summary_s1000.csv`.

## Computing dataset statistics

To regenerate the dataset-statistics CSV and LaTeX table:

```bash
python src/dataset_statistics.py \
    --min-size 3 \
    --max-size 25 \
    --csv results/data_statistics_k25.csv \
    --latex results/data_statistics_k25.tex
```

A subset of datasets can be selected with `--datasets`:

```bash
python src/dataset_statistics.py \
    --datasets emaileu enron dnc twitter \
    --min-size 3 \
    --max-size 25
```

## Rerunning the prediction experiments

Prediction instances are event–recipient pairs $(e,v)$, where the focal event is a group interaction with at least two recipients. Dyadic interactions are excluded as instances but are retained when constructing features and future labels.

The experiments use a temporally ordered split:

- first 50% for training;
- next 20% for validation and hyperparameter selection; and
- final 30% for testing.

Labels whose outcome windows cross a split boundary are excluded from that split.

The final experiments use:

- maximum team size $k\leq25$;
- overlap threshold $\theta=0.5$;
- logistic regression and LightGBM;
- validation-based hyperparameter selection; and
- 2,000 paired event-clustered bootstrap replicates.

### Email-Eu

```bash
python prediction/code/run_horizon_tables.py \
    --dataset emaileu \
    --horizons 1 2 3 5 7 10 15 20 30 \
    --train-q 0.5 \
    --val-q 0.7 \
    --max-size 25 \
    --min-recipients 2 \
    --theta 0.5 \
    --n-boot 2000 \
    --tune \
    --out-dir prediction/split_50_20_30_tuned
```

### Enron

```bash
python prediction/code/run_horizon_tables.py \
    --dataset enron \
    --horizons 1 2 3 5 7 10 15 20 30 \
    --train-q 0.5 \
    --val-q 0.7 \
    --max-size 25 \
    --min-recipients 2 \
    --theta 0.5 \
    --n-boot 2000 \
    --tune \
    --out-dir prediction/split_50_20_30_tuned
```

### DNC

```bash
python prediction/code/run_horizon_tables.py \
    --dataset dnc \
    --horizons 1 2 3 4 5 \
    --train-q 0.5 \
    --val-q 0.7 \
    --max-size 25 \
    --min-recipients 2 \
    --theta 0.5 \
    --n-boot 2000 \
    --tune \
    --out-dir prediction/split_50_20_30_tuned
```

### Twitter

```bash
python prediction/code/run_horizon_tables.py \
    --dataset twitter \
    --horizons 1 3 5 7 10 15 20 30 \
    --train-q 0.5 \
    --val-q 0.7 \
    --max-size 25 \
    --min-recipients 2 \
    --theta 0.5 \
    --n-boot 2000 \
    --tune \
    --out-dir prediction/split_50_20_30_tuned
```

When adding horizons to an existing result table, use `--merge` to preserve previously computed horizons:

```bash
python prediction/code/run_horizon_tables.py \
    --dataset emaileu \
    --horizons 35 49 \
    --train-q 0.5 \
    --val-q 0.7 \
    --n-boot 2000 \
    --tune \
    --merge \
    --out-dir prediction/split_50_20_30_tuned
```
