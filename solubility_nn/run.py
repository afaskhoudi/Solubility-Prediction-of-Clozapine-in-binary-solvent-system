"""Config-driven runner: one loop in place of the notebooks' duplicated cells.

Every cell in the four notebooks was the same pipeline with three switches
flipped, so here a run is a :class:`RunConfig` and the whole thesis grid is a
list of them. ``python run.py --grid model`` reproduces the eight
PCA/pretrain/physics configurations; ``--grid split`` reproduces the eight split
strategies at the best configuration.

What the three switches actually mean
-------------------------------------
``descriptor_fit``
    Which solvents the standardizer and PCA are fitted on. Every PCA
    configuration here fits on the 496 unique solvents of the generated
    COSMO/xTB dataset, which gives 61 components at 95% variance. That is the
    intended setup: the generated dataset is what the descriptor space is meant
    to be learned from. Note that this holds for the configuration labelled
    "PCA - no pretrain" too, so there the generated data enters through the
    feature space even though the network weights are trained from scratch.
    Fitting on the experimental solvents instead is possible
    (``descriptor_fit="experimental"``) but is not part of any grid.

``use_pca``
    Whether the standardized descriptors are compressed by that PCA at all.

``transfer_weights``
    Whether the network is pretrained on the COSMO/xTB rows and then fine-tuned.
    The whole network transfers and nothing is frozen.

Reproducibility
---------------
Each run reseeds from ``config.seed`` before building anything, and the split
signature is written to the results table, so two rows with the same signature
were scored on the same rows. Training is still only as deterministic as the
hardware: a CUDA run will not reproduce a CPU run digit for digit.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

import data as data_module
import evaluate as evaluate_module
import model as model_module
import splits as splits_module

HERE = Path(__file__).resolve().parent


def _find_dataset(filename: str) -> Path:
    """Look for a dataset next to this file, in a sibling ``data/`` folder, one
    folder up, or in the project folder, so the same command works from a clone
    of the repository and from a flat folder of files."""
    for folder in (HERE, HERE / "data", HERE.parent, HERE.parent / "data", Path("/mnt/project-files")):
        candidate = folder / filename
        if candidate.exists():
            return candidate
    return HERE / filename


DEFAULT_EXPERIMENTAL = _find_dataset("Clozapine_dataset.csv")
DEFAULT_PRETRAIN = _find_dataset("combined_file_XTB.csv")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RunConfig:
    """One configuration of the pipeline."""

    name: str

    # Data split
    split: str = "grouped_condition"
    solvent_pair: tuple[str, str] | None = None

    # Features
    use_pca: bool = False
    descriptor_fit: str = "experimental"  # "experimental" or "pretrain"
    pca_variance: float = 0.95

    # Model
    architecture: str = "weighted_sum"
    physics: bool = False
    transfer_weights: bool = False

    # Training
    seed: int = 42
    max_epochs: int = 600
    patience: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    pretrain_val_fraction: float = 0.2

    def __post_init__(self) -> None:
        if self.descriptor_fit not in {"experimental", "pretrain"}:
            raise ValueError("descriptor_fit must be 'experimental' or 'pretrain'")
        if self.split == "solvent_pair" and self.solvent_pair is None:
            raise ValueError("split='solvent_pair' needs solvent_pair=(smiles_1, smiles_2)")

    @property
    def needs_pretrain_data(self) -> bool:
        return self.transfer_weights or self.descriptor_fit == "pretrain"

    def to_columns(self) -> dict[str, object]:
        """The config fields that belong in the results table."""
        row = asdict(self)
        row["solvent_pair"] = "" if self.solvent_pair is None else "+".join(self.solvent_pair)
        return row


#: The eight PCA x pretrain x physics configurations of the notebooks, with the
#: ``descriptor_fit`` each one actually used.
MODEL_GRID: tuple[RunConfig, ...] = tuple(
    RunConfig(
        name=f"{'PCA' if use_pca else 'no-PCA'} | "
        f"{'pretrain' if transfer else 'no-pretrain'} | "
        f"{'physics' if physics else 'no-physics'}",
        use_pca=use_pca,
        descriptor_fit="pretrain" if (use_pca or transfer) else "experimental",
        transfer_weights=transfer,
        physics=physics,
    )
    for use_pca in (False, True)
    for transfer in (False, True)
    for physics in (False, True)
)

#: Solvent pairs held out one at a time in "Model Evaluation on splits".
HELD_OUT_PAIRS = {
    "water + 2-propanol": ("O", "OC(C)C"),
    "water + NMP": ("O", "CN1CCCC1=O"),
    "acetone + toluene": ("CC(=O)C", "Cc1ccccc1"),
}

#: The eight split strategies, all at PCA + pretrain + physics.
SPLIT_GRID: tuple[RunConfig, ...] = (
    RunConfig(name="random row split", split="random_row", use_pca=True,
              descriptor_fit="pretrain", transfer_weights=True, physics=True),
    *(
        RunConfig(name=f"held-out pair: {label}", split="solvent_pair", solvent_pair=pair,
                  use_pca=True, descriptor_fit="pretrain", transfer_weights=True, physics=True)
        for label, pair in HELD_OUT_PAIRS.items()
    ),
    *(
        RunConfig(name=f"{axis} {mode}", split=f"{axis}_{mode}", use_pca=True,
                  descriptor_fit="pretrain", transfer_weights=True, physics=True)
        for axis in ("temperature", "composition")
        for mode in ("interpolation", "extrapolation")
    ),
)

#: The descriptor-mixing baselines: plain Mordred descriptors, no PCA, no
#: pretraining, no physics head, so the only thing that changes is where
#: composition mixing happens. ``pure_component_mixing`` and
#: ``weighted_embedding`` are the same network, so only one of them is listed.
#: ``weighted_sum`` is the architecture the rest of the thesis uses; with
#: everything switched off it repeats the ``no-PCA | no-pretrain | no-physics``
#: run of :data:`MODEL_GRID`, and it is listed anyway so that all five mixing
#: schemes are reported side by side with figures of their own.
BASELINE_ARCHITECTURES = {
    "weighted concatenation": "weighted_concat",
    "concatenated composition": "concat_composition",
    "weighted sum": "weighted_sum",
    "shared encoder mixing": "pure_component_mixing",
    "order-invariant encoder": "order_invariant",
}

BASELINE_GRID: tuple[RunConfig, ...] = tuple(
    RunConfig(
        name=f"baseline: {label}",
        architecture=architecture,
        split="grouped_condition",
        use_pca=False,
        descriptor_fit="experimental",
        transfer_weights=False,
        physics=False,
    )
    for label, architecture in BASELINE_ARCHITECTURES.items()
)

GRIDS = {
    "model": MODEL_GRID,
    "split": SPLIT_GRID,
    "baseline": BASELINE_GRID,
    "all": MODEL_GRID + SPLIT_GRID + BASELINE_GRID,
}


# --------------------------------------------------------------------------- #
# Shared, reusable state
# --------------------------------------------------------------------------- #


@dataclass
class Workspace:
    """Everything that can be computed once and reused by every run.

    Mordred descriptors are the slow step and depend only on the SMILES, so a
    sweep computes them once here instead of once per configuration.
    """

    experimental: data_module.ExperimentalData
    experimental_fp: tuple[np.ndarray, np.ndarray]
    pretrain: data_module.PretrainData | None = None
    pretrain_fp: tuple[np.ndarray, np.ndarray] | None = None
    output_dir: Path = field(default_factory=lambda: Path("outputs"))

    @classmethod
    def build(
        cls,
        experimental_path: str | Path = DEFAULT_EXPERIMENTAL,
        pretrain_path: str | Path | None = DEFAULT_PRETRAIN,
        output_dir: str | Path = "outputs",
        cache_path: str | Path | None = None,
    ) -> "Workspace":
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        cache = data_module.DescriptorCache(cache_path or output_dir / "descriptor_cache.npz")
        calculator = data_module.make_calculator()

        experimental = data_module.load_experimental_data(experimental_path)
        fp1, fp2, _ = data_module.compute_descriptors(experimental.df, calculator, cache=cache)
        print(f"[workspace] experimental: {len(experimental)} rows, {fp1.shape[1]} raw descriptors")

        pretrain = pretrain_fp = None
        if pretrain_path is not None and Path(pretrain_path).exists():
            pretrain = data_module.load_pretrain_data(pretrain_path)
            pre_fp1, pre_fp2, _ = data_module.compute_descriptors(
                pretrain.df, calculator, smiles_columns=("SMILES_1",), cache=cache
            )
            pretrain_fp = (pre_fp1, pre_fp2)
            print(f"[workspace] pretrain: {len(pretrain)} rows, "
                  f"{pretrain.df['SMILES_1'].nunique()} unique solvents")
        elif pretrain_path is not None:
            print(f"[workspace] pretrain file not found at {pretrain_path}; "
                  "configurations that need it will be skipped")

        return cls(
            experimental=experimental,
            experimental_fp=(fp1, fp2),
            pretrain=pretrain,
            pretrain_fp=pretrain_fp,
            output_dir=output_dir,
        )

    def require_pretrain(self, config: RunConfig) -> None:
        if config.needs_pretrain_data and self.pretrain is None:
            raise RuntimeError(
                f"Configuration '{config.name}' needs the COSMO/xTB dataset "
                "(descriptor_fit='pretrain' or transfer_weights=True) but it was not loaded"
            )


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #


def _make_split(config: RunConfig, df: pd.DataFrame) -> splits_module.SplitResult:
    if config.split == "solvent_pair":
        assert config.solvent_pair is not None
        split = splits_module.solvent_pair_split(df, *config.solvent_pair)
    else:
        split = splits_module.get_split(df, config.split)
    split.check_disjoint(len(df))
    return split


def _fit_descriptor_transform(
    config: RunConfig,
    workspace: Workspace,
    split: splits_module.SplitResult,
    pretrain_train_idx: np.ndarray | None,
) -> data_module.DescriptorTransform:
    """Fit the feature transform on whichever solvent set the config names."""
    fp1, fp2 = workspace.experimental_fp

    if config.descriptor_fit == "pretrain":
        assert workspace.pretrain is not None and workspace.pretrain_fp is not None
        pre_fp1, pre_fp2 = workspace.pretrain_fp
        frame = workspace.pretrain.pca_frame()
        if config.use_pca:
            return data_module.DescriptorTransform.fit_unique_solvent_pca(
                frame, pre_fp1, pre_fp2, pretrain_train_idx,
                variance=config.pca_variance, seed=config.seed,
            )
        return data_module.DescriptorTransform.fit_standardizer(pre_fp1, pre_fp2, pretrain_train_idx)

    if config.use_pca:
        return data_module.DescriptorTransform.fit_unique_solvent_pca(
            workspace.experimental.df, fp1, fp2, split.train,
            variance=config.pca_variance, seed=config.seed,
        )
    return data_module.DescriptorTransform.fit_standardizer(fp1, fp2, split.train)


def _pretrain_network(
    config: RunConfig,
    workspace: Workspace,
    transform: data_module.DescriptorTransform,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[model_module.SolubilityModel, model_module.TrainingHistory]:
    assert workspace.pretrain is not None and workspace.pretrain_fp is not None
    pre_fp1, pre_fp2 = workspace.pretrain_fp
    features = [
        *transform.transform_pair(pre_fp1, pre_fp2),
        workspace.pretrain.x1,
        workspace.pretrain.temperature,
        workspace.pretrain.target,
    ]
    # Validation rows are reused as the (unused) test loader during pretraining.
    train_loader, val_loader, _ = data_module.loaders_for_split(
        features, train_idx, val_idx, val_idx, batch_size=config.batch_size
    )
    network = model_module.build_model(
        transform.n_features_out, config.architecture, physics=config.physics
    )
    print(f"[pretrain] {len(train_idx)} train rows | {network.count_parameters()} parameters")
    history = model_module.train_model(
        network, train_loader, val_loader,
        max_epochs=config.max_epochs, patience=config.patience,
        learning_rate=config.learning_rate, weight_decay=config.weight_decay,
    )
    print(f"[pretrain] best val loss {history.best_val_loss:.6f} at epoch {history.best_epoch}")
    return network, history


def run_configuration(
    config: RunConfig,
    workspace: Workspace,
    save_figures: bool = True,
) -> evaluate_module.RunResult:
    """Run one configuration end to end and return its result."""
    started = time.time()
    print(f"\n=== {config.name} ===")
    workspace.require_pretrain(config)
    data_module.seed_everything(config.seed)

    split = _make_split(config, workspace.experimental.df)
    print(split.summary())

    pretrain_train_idx = pretrain_val_idx = None
    if config.needs_pretrain_data:
        assert workspace.pretrain is not None
        pretrain_train_idx, pretrain_val_idx = data_module.holdout_indices(
            len(workspace.pretrain), test_size=config.pretrain_val_fraction, seed=config.seed
        )

    transform = _fit_descriptor_transform(config, workspace, split, pretrain_train_idx)
    print(f"[features] {transform.n_features_out} features, fitted on {transform.fitted_on}")

    pretrain_history = None
    if config.transfer_weights:
        pretrained, pretrain_history = _pretrain_network(
            config, workspace, transform, pretrain_train_idx, pretrain_val_idx
        )
        checkpoint = workspace.output_dir / f"pretrained_{_slug(config.name)}.pt"
        model_module.save_checkpoint(pretrained, checkpoint, seed=config.seed)

    fp1, fp2 = transform.transform_pair(*workspace.experimental_fp)
    features = [fp1, fp2, workspace.experimental.x1,
                workspace.experimental.temperature, workspace.experimental.target]
    train_loader, val_loader, test_loader = data_module.loaders_for_split(
        features, split.train, split.val, split.test, batch_size=config.batch_size
    )

    network = model_module.build_model(
        transform.n_features_out, config.architecture, physics=config.physics
    )
    if config.transfer_weights:
        model_module.load_pretrained_weights(network, checkpoint)
        print("[fine-tune] pretrained weights loaded")

    history = model_module.train_model(
        network, train_loader, val_loader,
        max_epochs=config.max_epochs, patience=config.patience,
        learning_rate=config.learning_rate, weight_decay=config.weight_decay,
    )

    predictions = {
        "Train": model_module.predict(network, train_loader),
        "Val": model_module.predict(network, val_loader),
        "Test": model_module.predict(network, test_loader),
    }

    result = evaluate_module.RunResult(
        config=config.to_columns(),
        predictions=predictions,
        extra={
            "n_features": transform.n_features_out,
            "n_parameters": network.count_parameters(),
            "split_signature": split.signature,
            "best_epoch": history.best_epoch,
            "last_epoch": history.last_epoch,
            "stopped_early": history.stopped_early,
            "best_val_loss": history.best_val_loss,
            "pretrain_best_val_loss": (
                pretrain_history.best_val_loss if pretrain_history else np.nan
            ),
            "runtime_s": round(time.time() - started, 1),
        },
    )
    print(result.summary())

    if save_figures:
        slug = _slug(config.name)
        figures = workspace.output_dir / "figures"
        evaluate_module.plot_parity(predictions, figures / f"parity_{slug}.png", title=config.name)
        evaluate_module.plot_loss_curves(history, figures / f"loss_{slug}.png", title=config.name)
        frame = evaluate_module.predictions_frame(
            result,
            df=workspace.experimental.df,
            indices={"Train": split.train, "Val": split.val, "Test": split.test},
        )
        frame.to_csv(workspace.output_dir / f"predictions_{slug}.csv", index=False)
        evaluate_module.plot_residuals(
            frame, "Temperature (K)", figures / f"residuals_{slug}.png", title=config.name
        )

    torch_checkpoint = workspace.output_dir / f"model_{_slug(config.name)}.pt"
    model_module.save_checkpoint(network, torch_checkpoint, seed=config.seed)
    transform.save(workspace.output_dir / f"transform_{_slug(config.name)}.pkl")
    return result


def run_sweep(
    configs: Sequence[RunConfig],
    workspace: Workspace,
    results_path: str | Path | None = None,
    save_figures: bool = True,
    stop_on_error: bool = False,
) -> tuple[list[evaluate_module.RunResult], pd.DataFrame]:
    """Run every configuration, writing the results table after each one.

    Writing as it goes means a sweep interrupted after five of eight
    configurations still leaves five usable rows on disk.
    """
    results: list[evaluate_module.RunResult] = []
    results_path = Path(results_path) if results_path else workspace.output_dir / "results.csv"

    for index, config in enumerate(configs, start=1):
        print(f"\n########## [{index}/{len(configs)}] {config.name}")
        try:
            results.append(run_configuration(config, workspace, save_figures=save_figures))
        except Exception as error:  # noqa: BLE001 - one bad config should not lose the rest
            if stop_on_error:
                raise
            print(f"[error] '{config.name}' failed: {type(error).__name__}: {error}")
            continue
        evaluate_module.write_results(results, results_path)

    table = evaluate_module.results_table(results)
    if len(table):
        evaluate_module.plot_split_comparison(
            table, "test_rmse", "name",
            workspace.output_dir / "figures" / "test_rmse_by_configuration.png",
        )
        print("\n" + table[["name", "test_r2", "test_rmse", "test_mae", "n_features"]].to_string(index=False))
    return results, table


def _slug(text: str) -> str:
    keep = [c if c.isalnum() else "-" for c in text.lower()]
    return "".join(keep).strip("-").replace("----", "-").replace("---", "-").replace("--", "-")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", choices=sorted(GRIDS), default="model")
    parser.add_argument("--data", default=str(DEFAULT_EXPERIMENTAL))
    parser.add_argument("--pretrain-data", default=str(DEFAULT_PRETRAIN))
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=600)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--only", default=None, help="substring filter on configuration names")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="list the configurations and exit")
    args = parser.parse_args(argv)

    configs = [
        replace(c, seed=args.seed, max_epochs=args.max_epochs, patience=args.patience)
        for c in GRIDS[args.grid]
        if args.only is None or args.only.lower() in c.name.lower()
    ]
    if not configs:
        print(f"No configuration in grid '{args.grid}' matches --only {args.only!r}")
        return 1

    print(f"{len(configs)} configuration(s) in grid '{args.grid}':")
    for config in configs:
        print(f"  - {config.name}")
    if args.dry_run:
        print("\n" + json.dumps([c.to_columns() for c in configs], indent=2, default=str))
        return 0

    workspace = Workspace.build(args.data, args.pretrain_data, args.output_dir)
    _, table = run_sweep(configs, workspace, save_figures=not args.no_figures)
    return 0 if len(table) == len(configs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
