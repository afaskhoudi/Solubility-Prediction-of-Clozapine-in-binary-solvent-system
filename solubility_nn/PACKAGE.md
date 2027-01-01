# solubility_nn

A clean version of the thesis code: predicting the solubility of clozapine in
binary solvent systems with a hybrid neural network.

The four original notebooks are **unchanged** and remain the reference for the
numbers in chapter 4:

* `Baseline (No physics_NO PCA- NO pretrain).ipynb`
* `Data-Driven.ipynb`
* `Hybrid model.ipynb`
* `Model Evaluation on splits.ipynb`

## Layout

| File | What is in it |
| --- | --- |
| `splits.py` | The seven split strategies, all returning one `SplitResult` with positional indices, a signature and a leakage report |
| `data.py` | Loading and validating both datasets, Mordred descriptors with an on-disk cache, the train-only standardizer and the unique-solvent PCA |
| `model.py` | The six architectures, the van 't Hoff output layer as a flag, the training loop with early stopping, checkpointing and weight transfer |
| `evaluate.py` | Metrics, the results table and CSV, parity plots, loss curves, residual plots, configuration comparison |
| `run.py` | `RunConfig`, the configuration grids and the sweep loop, plus a command line interface |
| `Runner.ipynb` | A thin notebook that drives `run.py` |

## Running it

`Clozapine_dataset.csv` and `combined_file_XTB.csv` are found automatically in
the repository root, so no paths need editing.

```bash
pip install -r requirements.txt
cd solubility_nn

python run.py --grid all --dry-run          # list the configurations, run nothing
python run.py --grid model --output-dir outputs    # the 8 PCA/pretrain/physics runs
python run.py --grid split --output-dir outputs    # the 8 split strategies
python run.py --grid all   --output-dir outputs    # all 16, one after another
python run.py --grid model --only "PCA | pretrain | physics"
```

Expect roughly 30 to 60 minutes for all 16 configurations on a laptop CPU, plus
a few minutes the first time for Mordred on the 496 solvents of the generated
dataset (cached in `outputs/descriptor_cache.npz` afterwards). A GPU is used
automatically if torch finds one. Each configuration is written to
`outputs/results.csv` as it finishes, so an interrupted run keeps what it had.

`outputs/results.csv` holds one row per configuration; `outputs/predictions_*.csv`
the per-row errors and `outputs/figures/` the plots.

## What the three switches mean

The notebook labels are not quite what they sound like, so `RunConfig` splits
them into three fields:

* **`descriptor_fit`** — which solvents the standardizer and PCA are fitted on.
  Every PCA configuration in the grids fits on the **496 unique solvents of the
  generated COSMO/xTB dataset** (61 components at 95% variance), which is the
  intended setup. Worth keeping in mind for the text: this holds for the
  configuration labelled "PCA - no pretrain" as well, so there the generated
  data enters through the feature space even though the weights are trained from
  scratch. Fitting on the experimental solvents instead is still possible
  (`descriptor_fit="experimental"`) but is not part of any grid; the notebook
  cell that did it that way was a test, not a reported configuration.
* **`use_pca`** — whether that PCA is applied at all.
* **`transfer_weights`** — whether the network is pretrained on the COSMO/xTB
  rows and then fine-tuned. The whole network transfers; nothing is frozen.

## Findings from the refactor

Three things came out of reading the four notebooks side by side. None of them
change a number already in the thesis, but two change how a number should be
described.

1. **`WeightedEmbeddingModel` and `PureComponentMixingModel` are the same
   network.** Identical layers, identical parameter count (3489 at `n_desc=8`),
   identical output from the same seed. They should not be reported as two
   architectures. `model.py` keeps both names, one as an alias of the other.
2. **`grouped_condition_split` behaves like a random split, by design.** It
   groups by (temperature, composition) only, not by solvent, so 58 of its 60
   test conditions also appear in train. That is intended — it is the easy
   baseline split that the harder strategies are compared against — so no code
   change. The only thing to watch is the wording: the text should not describe
   it as a strict or leakage-free split.
3. **The duplicated cell.** `Data-Driven.ipynb` contains "PCA - NO pretrain - NO
   Physics" twice (cells 3 and 4). In the package it is one configuration.

Two smaller drifts between the notebooks are now single defaults, both
documented where they are used: the held-out-pair split used `val_size=0.2` in
three notebooks and `0.15` in the fourth (default `0.15` here), and the
pretraining validation fraction was `0.3` in the no-PCA variant and `0.2`
elsewhere (default `0.2`, settable per run).

## On reproducing the numbers

This package was checked against the four exploratory notebooks it replaces, by
extracting their code and comparing split indices, descriptor matrices,
parameter values from the same seed and forward outputs: all identical. It does
not reproduce those notebooks' saved **outputs** bit for bit:
rerunning the pretraining PCA today gives 61 components at 0.950630 explained
variance where the saved output says 0.950345, which points at a different
Mordred or RDKit version, or a slightly different data file, at the time those
cells were run. Component count and feature width are the same, so the
architecture and the tables are unaffected, but a metric regenerated here can
differ in the third decimal from the one in the notebook.

A full 600-epoch sweep of all 16 configurations was run from this package and is
in `../results/sweep_16_configurations.csv`. It lands close to the notebooks: composition
extrapolation gives a test RMSE of 0.4645 against 0.4661 in the notebook, and
PCA + pretraining + physics gives 0.1162 against 0.1096. Differences of that
size are expected from the version drift above plus the stochastic parts of
training, not from the refactor.
