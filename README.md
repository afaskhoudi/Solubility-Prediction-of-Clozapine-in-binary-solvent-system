# Solubility Prediction of Clozapine in Binary Solvent Systems

Machine-learning models for predicting the aqueous/organic solubility (log *S*) of the drug **clozapine** in binary solvent mixtures, with a focus on how much physical structure and physics-based pretraining actually buy over a plain data-driven model.

Two ingredients drive the design:

- **COSMO-RS / XTB pretraining.** A model is first trained on 6000 computationally generated solubility points (`combined_file_XTB.csv`), then fine-tuned on the 684 experimental points. The pretraining step can optionally carry a PCA basis fitted once on the unique solvents seen during pretraining.
- **A physics-informed output head.** Instead of predicting log *S* directly, the network predicts the two coefficients of a van 't Hoff–type relation and the temperature is applied analytically:

  $$\log S = A + \frac{B}{T}, \qquad A \in [2,\,10], \quad B \in [-3200,\,-150]$$

  *A* and *B* come from a small MLP applied to the mole-fraction-weighted Mordred descriptors of the two solvents, and each is bounded through a sigmoid so the head cannot leave physically plausible ranges.

The ablations walk through the crossings of three switches: **PCA on/off**, **COSMO-RS pretraining on/off**, **physics head on/off**, plus a set of generalization splits (unseen solvent pair, temperature interpolation/extrapolation, composition interpolation/extrapolation).

## Repository layout

```
.
├── Clozapine_dataset.csv      # 684 experimental solubility points
├── combined_file_XTB.csv      # 6000 COSMO-RS/XTB points used for pretraining
├── solubility_nn/             # the notebooks refactored into a package + config-driven runner
│   ├── splits.py              # the seven split strategies
│   ├── data.py                # datasets, Mordred descriptors, standardizer, unique-solvent PCA
│   ├── model.py               # the six architectures, van 't Hoff head, training loop
│   ├── evaluate.py            # metrics, results table, figures
│   ├── run.py                 # RunConfig, the configuration grids, CLI
│   ├── Runner.ipynb           # thin notebook that drives run.py
│   └── PACKAGE.md
├── cosmo_xtb/                 # quantum-chemistry dataset generation (ORCA + xTB + openCOSMO-RS)
│   ├── generate_cosmo_files.py      # stage 1: geometries and sigma profiles
│   ├── compute_solubility_grid.py   # stage 2: solubility over the temperature grid
│   ├── first_100.csv          # 100-solvent x 12-temperature grid
│   ├── clozapine_pure_solvent_pretrain_100.csv
│   ├── cosmo_calcs/
│   │   └── cosmo_manifest.csv # solvent -> sigma-profile file map
│   └── requirements.txt
└── results/
    ├── sweep_16_configurations.csv  # one row per configuration
    └── figures/               # parity plot, loss curve and residual plot per configuration
```

The work started as four exploratory notebooks, one per group of configurations, each re-declaring the same utility cell. `solubility_nn/` is that pipeline refactored into a package: the three switches became fields of a `RunConfig`, the eight split strategies live in one module, and the whole ablation grid runs from one loop instead of near-duplicate cells. It was checked against those notebooks — split indices, descriptor matrices, parameter values from the same seed and forward outputs all identical — so it is a reorganization, not a re-implementation. See `solubility_nn/PACKAGE.md`.

The notebooks themselves were removed once the package replaced them; they remain in the git history at commit `d4b5d77` if the original cells are ever needed.

```bash
pip install -r requirements.txt
cd solubility_nn
python run.py --grid all --dry-run                 # list the 16 configurations
python run.py --grid all --output-dir outputs      # run them, ~25 min on a laptop CPU
```

## Data

**`Clozapine_dataset.csv`** — 684 rows, experimental.

| Column | Meaning |
|---|---|
| `LogS` | Target: decimal log of solubility (mol fraction basis) |
| `Temperature (K)` | 278.15–333.15 K |
| `Drug` | Always `Clozapine` |
| `Solvent_1`, `Solvent_2` | Solvent names of the binary pair |
| `SMILES_1`, `SMILES_2` | SMILES of the two solvents |
| `comp_1`, `comp_2` | Mole fractions, summing to 100 |

**`combined_file_XTB.csv`** — 6000 rows, COSMO-RS (XTB level) pure-solvent solubilities used only for pretraining. Columns: `Solvent`, `SMILES_1`, `comp_1`, `Temperature`, `MWt (g/mol)`, `x_solute_non_iter`, `x_solute_iter`, `LogS_non_iter`, `LogS`. It is the merge of several solvent batches; the rows of the 100-solvent batch in `cosmo_xtb/` appear in it verbatim.

## Generating the COSMO-RS pretraining data

`cosmo_xtb/` holds the pipeline that produced the pretraining set, in two stages:

1. **Sigma profiles** (`generate_cosmo_files.py`). A grid of 100 solvents × 12 temperatures (278.15–333.15 K) is read from `first_100.csv`. For each molecule: RDKit generates 5 conformers and minimises them with MMFF (UFF fallback), the lowest-energy conformer is refined with **GFN2-xTB** (`xtb --opt --gfn 2`), and the optimised geometry goes into an **ORCA** COSMO-RS single point (`!COSMORS`, DFT BP86/def2-TZVPD). The keeper is `<name>.solute.orcacosmo`, the molecule's own sigma profile. Clozapine is run the same way, once. Runs are resumable — a molecule whose `.solute.orcacosmo` already exists is skipped — and the results are indexed in `cosmo_manifest.csv`.
2. **Solubility solve** (`compute_solubility_grid.py`). For each grid row, `openCOSMO-RS` (openCOSMORS24a parameterization) gives ln γ for the clozapine/solvent pair, and the solubility follows from the fusion-property relation with ΔH_fus = 34.35 kJ/mol, T_fus = 456.43 K:

   - *non-iterative*: infinite-dilution γ, closed form, `x = exp(-ΔH_fus/R (1/T − 1/T_fus) − ln γ∞)`
   - *iterative*: `scipy.optimize.fsolve` on the full equilibrium condition `ln γ + ln x = −ΔH_fus/R (1/T − 1/T_fus)`

   Mole fractions are converted to log S on the g/100 g scale via the molar masses (clozapine 326.82 g/mol), and the result is written to `clozapine_pure_solvent_pretrain_100.csv`.

**This repository carries one batch of that run.** The 100-solvent batch documented here is 1200 grid rows (100 solvents × 12 temperatures). The same pipeline was then run unchanged on four further solvent batches, so the full pretraining set covers **496 solvents × 12 temperatures** (278.15–333.15 K, 6000 rows). Merged into a single table it becomes `combined_file_XTB.csv` at the repository root, which holds 496 distinct solvents and 496 distinct SMILES. Only the 100-solvent batch is shipped per molecule here (code, grid, manifest, sigma profiles); the remaining ~400 solvents went through exactly the same two scripts.

Only the code, the input grid, the manifest and the resulting table of that batch are kept in the repository. ORCA's raw working files (`.gbw`, `.densities` and the rest of the per-molecule scratch — about 1.4 GB for 101 molecules) are not versioned.

The **sigma profiles themselves are published as a release asset** instead of being committed, so the thermodynamics half of the pipeline runs without ORCA:

```bash
cd cosmo_xtb
unzip cosmo_sigma_profiles_100_solvents.zip     # creates cosmo_calcs/<name>/<name>.solute.orcacosmo
```

Download: [`cosmo-sigma-profiles` release](https://github.com/afaskhoudi/Solubility-Prediction-of-Clozapine-in-binary-solvent-system/releases/tag/cosmo-sigma-profiles) — 101 `.solute.orcacosmo` files, 22.6 MB uncompressed, 5.2 MB zipped. The extracted layout matches `cosmo_manifest.csv`, so stage 2 needs only `opencosmorspy`, no ORCA and no xtb.

Regenerating them from scratch instead requires ORCA 6.x, xTB and the ORCA Python Interface (`opi`) installed. See `cosmo_xtb/requirements.txt`.

## Method

**Descriptors.** 681 Mordred descriptors per solvent. Columns that are non-finite or constant in the training set are dropped (leaving 201 when fitted on the experimental training rows, 314 when fitted on the 496 generated solvents). A `TrainOnlyStandardizer` is fitted only on training rows, so no validation or test statistics leak into scaling.

**PCA (optional).** One shared PCA (95 % explained variance, 61 components) is fitted on the *unique training solvents only* — each chemical contributes one row rather than one row per data point. In the pretraining variants the PCA basis and standardizer are fitted on the pretraining set and reused unchanged during fine-tuning.

**Splits.** The primary evaluation holds out the **water + 2-propanol** pair entirely (103 rows) as the test set and uses `GroupShuffleSplit` on symmetric solvent-pair keys for validation, so a pair appearing in training cannot reappear in validation as B+A. Alternative splits: random row split, other unseen pairs (water + NMP, acetone + toluene), temperature interpolation/extrapolation, and composition interpolation/extrapolation.

**Model families.**
- Descriptor mixing baselines: weighted concatenation `[fp1·x1, fp2·x2, T]`, weighted sum `[x1·fp1 + x2·fp2, T]`, and an order-invariant shared-encoder variant that averages both concatenation orders.
- Data-driven: MLP on the same mixed representation, log *S* predicted directly.
- Hybrid: MLP on the mixed representation, van 't Hoff head as above.

**Training.** Adam, learning rate 1e-3, weight decay 1e-5, batch size 32, MSE loss, up to 600 epochs with early stopping (patience 50) on validation loss, seed 42 throughout. The hidden stack is 64 → 32 → 16 for the hybrid backbone, dropout 0.1, Tanh activations.

## Configurations

| Grid | What it covers |
|---|---|
| `--grid model` | The eight crossings of PCA × COSMO-RS pretraining × physics head |
| `--grid split` | The final configuration (PCA + pretraining + physics) on eight splits: random rows, three unseen solvent pairs, temperature interpolation/extrapolation, composition interpolation/extrapolation |
| `--grid all` | Both, sixteen runs |

`python run.py --grid all --dry-run` lists them without running anything.

## Results

Every number below comes from one sweep of the sixteen configurations run from `solubility_nn`, single seed 42, recorded in `results/sweep_16_configurations.csv`. `results/figures/` holds a parity plot, a training-loss curve and a residual plot for each, plus `test_rmse_by_configuration.png`. Test-set R², RMSE and MAE are in log *S* units.

**Ablation.** All eight runs use the grouped-condition split (103 test rows), which holds out whole (temperature, composition) groups and behaves like a random split.

| PCA | Pretraining | Physics head | Features | R² | RMSE | MAE |
|---|---|---|---|---|---|---|
| no PCA | no | no | 201 | 0.970 | 0.164 | 0.108 |
| no PCA | no | yes | 201 | 0.985 | 0.117 | 0.078 |
| no PCA | yes | no | 314 | 0.980 | 0.134 | 0.081 |
| no PCA | yes | yes | 314 | 0.992 | 0.087 | 0.055 |
| PCA | no | no | 61 | 0.958 | 0.196 | 0.117 |
| PCA | no | yes | 61 | 0.980 | 0.136 | 0.080 |
| PCA | yes | no | 61 | 0.973 | 0.157 | 0.082 |
| PCA | yes | yes | 61 | 0.985 | 0.116 | 0.068 |

The physics head helps in every pairing, and pretraining helps more than PCA does: the best run keeps the full 314-descriptor space and adds both pretraining and the van 't Hoff head, while the worst switches the head off and compresses to 61 components. The spread between best and worst is 0.087 to 0.196 RMSE, so the switches matter more here than on the old per-pair holdout, but this is still a single seed without error bars.

**Generalization of the final configuration (PCA + pretraining + physics head):**

| Split | Test rows | R² | RMSE | MAE |
|---|---|---|---|---|
| Random row split | 103 | 0.989 | 0.103 | 0.058 |
| Unseen pair: water + 2-propanol | 99 | 0.796 | 0.304 | 0.260 |
| Unseen pair: water + NMP | 99 | 0.100 | 0.840 | 0.741 |
| Unseen pair: acetone + toluene | 63 | 0.543 | 0.094 | 0.077 |
| Temperature interpolation | 77 | 0.991 | 0.081 | 0.035 |
| Temperature extrapolation | 154 | 0.981 | 0.125 | 0.098 |
| Composition interpolation | 70 | 0.986 | 0.068 | 0.054 |
| Composition extrapolation | 132 | 0.875 | 0.465 | 0.254 |

The pattern is the expected one: interpolation in temperature or composition is easy, extrapolation in composition is not, and a solvent pair the model has never seen is hardest of all — water + NMP drops to R² = 0.10. The acetone + toluene split has a low RMSE but a weak R², which happens when the held-out block has little variance of its own; RMSE should be read there, not R².

**Descriptor-mixing baselines.** `--grid baseline` runs the five mixing schemes with PCA, pretraining and the physics head all switched off, so the only thing that changes is where composition mixing happens. Same grouped-condition split, same 201 descriptors, same seed; results in `results/baseline_architectures.csv`.

| Mixing scheme | Parameters | R² | RMSE | MAE |
|---|---|---|---|---|
| Weighted concatenation | 27 969 | 0.982 | 0.127 | 0.081 |
| Weighted sum | 15 105 | 0.970 | 0.166 | 0.109 |
| Concatenated composition | 28 033 | 0.960 | 0.191 | 0.121 |
| Order-invariant encoder | 16 097 | 0.949 | 0.215 | 0.141 |
| Shared encoder mixing | 15 841 | 0.939 | 0.236 | 0.151 |

Weighted sum is the scheme the rest of the thesis uses, so its row repeats the `no PCA / no pretraining / no physics` configuration of the ablation and acts as the reference the other four are read against. Weighted concatenation beats it here, but it also carries nearly twice the parameters and loses the order symmetry: swapping solvent 1 and solvent 2 changes its prediction, which the dataset's arbitrary column order makes awkward to defend. The order-invariant encoder enforces that symmetry and pays for it.

These five rows were run in a different environment from the sixteen above, so the weighted-sum row reads 0.166 where the matching ablation row reads 0.164. The gap is cross-machine variation in training, not a difference in configuration.

## Running the models

```bash
pip install -r requirements.txt
cd solubility_nn
python run.py --grid all --output-dir outputs
```

`Clozapine_dataset.csv` and `combined_file_XTB.csv` are found automatically in the repository root. All sixteen configurations take roughly 25 minutes on a laptop CPU, plus a few minutes the first time for Mordred on the 496 generated solvents, which is then cached in `outputs/descriptor_cache.npz`. A CUDA device is used when available.

`outputs/results.csv` is written after each configuration, so an interrupted run keeps what it had. `solubility_nn/Runner.ipynb` does the same from a notebook if you prefer.

Checkpoints (`model_*.pt`) and feature transforms (`transform_*.pkl`) are written per configuration; those binaries are git-ignored and regenerated on the first run.

## Notes and limitations

- One drug (clozapine) and one solvent-pair test block plus four alternative splits — this is a study of model structure, not a broad solubility benchmark.
- Single seed per configuration. No error bars are reported, so small gaps between rows in the ablation table should not be over-read.
- Descriptor dropping and standardization depend on the training rows of each split, so configurations are not strictly feature-identical across the grid.
- The physical constraint here is deliberately weak: only the *form* of the temperature dependence is imposed. *A* and *B* are still learned from descriptors.

## Citation

If you use this code or data, please cite the associated master's thesis (University of Padova, Department of Industrial Engineering):

> Solubility Prediction of Clozapine in Binary Solvent Systems with COSMO-RS and Machine Learning, 2026.

## License

Released under the MIT License — see `LICENSE`.
