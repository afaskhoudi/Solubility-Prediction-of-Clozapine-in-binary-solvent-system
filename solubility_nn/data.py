"""Dataset loading, Mordred descriptors and the train-only feature transforms.

This replaces the data-handling half of the four notebooks: ``load_raw_data``,
``make_calculator``, ``smiles_to_mordred``, ``compute_fingerprints``,
``TrainOnlyStandardizer``, ``compact_descriptors_unique_solvents`` and
``make_loaders``, which were copied into every notebook with small drifts.

The two feature pipelines the thesis compares are the same object here:

``DescriptorTransform.fit_standardizer(...)``
    Full standardized Mordred descriptors, no PCA (the "no PCA" configurations).
``DescriptorTransform.fit_unique_solvent_pca(...)``
    Standardize and then compress with one PCA fitted on the **unique solvents of
    the training set only**, so a solvent that appears in 200 rows does not
    dominate the components (the "PCA" configurations).

Both are fitted on training rows only, which is what keeps the test metrics
honest. A fitted transform can be saved with :meth:`DescriptorTransform.save`
and reloaded, which is how a pretrained PCA space is carried from the
pretraining stage to fine-tuning.

Descriptor caching
------------------
Mordred is the slow step and depends only on the SMILES, never on the split. The
loaders take a ``cache_path`` and store one row per unique SMILES, so a whole
sweep of configurations computes descriptors once.
"""

from __future__ import annotations

import pickle
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from mordred import (
    ABCIndex,
    AcidBase,
    Aromatic,
    BCUT,
    BondCount,
    CarbonTypes,
    Calculator,
    Chi,
    Constitutional,
    CPSA,
    EccentricConnectivityIndex,
    EState,
    HydrogenBond,
    KappaShapeIndex,
    Lipinski,
    LogS,
    McGowanVolume,
    MoeType,
    Polarizability,
    RingCount,
    RotatableBond,
    SLogP,
    TopoPSA,
    TopologicalCharge,
    TopologicalIndex,
    VdwVolumeABC,
    Weight,
    ZagrebIndex,
)
from rdkit import Chem
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#: The 27 Mordred descriptor modules used throughout the thesis. Order matters:
#: it fixes the column order of the raw descriptor matrix, so a cache written by
#: one run stays valid for the next only while this list is unchanged.
DESCRIPTOR_CLASSES = [
    SLogP,
    TopoPSA,
    HydrogenBond,
    McGowanVolume,
    Polarizability,
    Weight,
    LogS,
    Lipinski,
    MoeType,
    CPSA,
    RotatableBond,
    RingCount,
    Aromatic,
    KappaShapeIndex,
    Constitutional,
    EState,
    BCUT,
    VdwVolumeABC,
    TopologicalIndex,
    ZagrebIndex,
    ABCIndex,
    AcidBase,
    BondCount,
    CarbonTypes,
    Chi,
    EccentricConnectivityIndex,
    TopologicalCharge,
]

REQUIRED_EXPERIMENTAL_COLUMNS = (
    "LogS",
    "Temperature (K)",
    "SMILES_1",
    "SMILES_2",
    "comp_1",
    "comp_2",
)


def seed_everything(seed: int = SEED) -> None:
    """Seed Python, NumPy and torch, and put cuDNN in deterministic mode."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_calculator() -> Calculator:
    return Calculator(DESCRIPTOR_CLASSES, ignore_3D=True)


# --------------------------------------------------------------------------- #
# Descriptors
# --------------------------------------------------------------------------- #


def smiles_to_descriptors(smiles: object, calculator: Calculator) -> np.ndarray:
    """Descriptor vector for one SMILES; any failure becomes NaN.

    NaNs are kept rather than filled here, so that
    :class:`TrainOnlyStandardizer` can decide what to drop using training data
    alone.
    """
    n_desc = len(calculator.descriptors)
    if pd.isna(smiles) or not str(smiles).strip():
        return np.full(n_desc, np.nan, dtype=np.float64)
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.full(n_desc, np.nan, dtype=np.float64)

    values = []
    for value in calculator(mol):
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            value = np.nan
        values.append(value if np.isfinite(value) else np.nan)
    return np.asarray(values, dtype=np.float64)


class DescriptorCache:
    """One descriptor row per unique SMILES, persisted as ``.npz``."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self.table: dict[str, np.ndarray] = {}
        if self.path is not None and self.path.exists():
            with np.load(self.path, allow_pickle=False) as archive:
                smiles = archive["smiles"]
                matrix = archive["descriptors"]
            self.table = {str(s): matrix[i] for i, s in enumerate(smiles)}
            print(f"[DescriptorCache] loaded {len(self.table)} SMILES from {self.path}")

    def get(self, smiles_list: Iterable[object], calculator: Calculator) -> dict[str, np.ndarray]:
        wanted = [str(s) for s in smiles_list]
        missing = [s for s in dict.fromkeys(wanted) if s not in self.table]
        if missing:
            print(f"[DescriptorCache] computing Mordred for {len(missing)} new SMILES")
            for smiles in missing:
                self.table[smiles] = smiles_to_descriptors(smiles, calculator)
            self.save()
        return {s: self.table[s] for s in wanted}

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        smiles = np.array(list(self.table), dtype=object).astype(str)
        matrix = np.vstack([self.table[s] for s in self.table])
        np.savez_compressed(self.path, smiles=smiles, descriptors=matrix)


def compute_descriptors(
    df: pd.DataFrame,
    calculator: Calculator | None = None,
    smiles_columns: Sequence[str] = ("SMILES_1", "SMILES_2"),
    cache: DescriptorCache | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Raw descriptor matrices for both solvent columns.

    Each unique SMILES is computed once and then broadcast to its rows, which is
    what the notebooks' ``compute_fingerprints`` did; the cache makes that hold
    across runs as well.

    Returns ``(fp1, fp2, lookup)``. When ``smiles_columns`` names a single
    column (a pure-solvent dataset) ``fp2`` is a copy of ``fp1``, matching the
    pure-solvent placeholder used during pretraining.
    """
    calculator = calculator or make_calculator()
    cache = cache if cache is not None else DescriptorCache()

    column_1 = smiles_columns[0]
    column_2 = smiles_columns[1] if len(smiles_columns) > 1 else column_1

    all_smiles = pd.concat([df[column_1], df[column_2]]) if column_2 != column_1 else df[column_1]
    lookup = cache.get(pd.unique(all_smiles), calculator)

    fp1 = np.vstack([lookup[str(s)] for s in df[column_1]])
    fp2 = fp1.copy() if column_2 == column_1 else np.vstack([lookup[str(s)] for s in df[column_2]])
    return fp1, fp2, lookup


# --------------------------------------------------------------------------- #
# Train-only feature transforms
# --------------------------------------------------------------------------- #


class TrainOnlyStandardizer:
    """Drop descriptors unusable in training, then z-score the rest.

    A column is dropped when it has any non-finite value in the training rows
    (Mordred failed for some solvent) or when it is constant in training. Both
    decisions use training data only; at transform time a non-finite value in a
    kept column is replaced by the training mean, which maps to exactly zero
    after scaling.
    """

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.keep: np.ndarray | None = None
        self.report: dict[str, int] = {}

    def fit(self, arrays: Sequence[np.ndarray] | np.ndarray) -> "TrainOnlyStandardizer":
        if isinstance(arrays, np.ndarray):
            arrays = [arrays]
        stacked = np.vstack(arrays).astype(np.float64)
        finite = np.isfinite(stacked)
        no_missing = finite.all(axis=0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.mean = np.nanmean(stacked, axis=0)
            self.scale = np.nanstd(stacked, axis=0)

        non_constant = self.scale > 1e-12
        self.keep = no_missing & non_constant
        self.mean = np.where(self.keep, self.mean, 0.0)
        self.scale = np.where(self.keep, self.scale, 1.0)

        self.report = {
            "n_total": int(stacked.shape[1]),
            "n_dropped_nan": int((~no_missing).sum()),
            "n_dropped_constant": int((no_missing & ~non_constant).sum()),
            "n_remaining": int(self.keep.sum()),
        }
        print(
            "[TrainOnlyStandardizer] Descriptors: "
            f"{self.report['n_total']} total | {self.report['n_dropped_nan']} dropped (NaN) | "
            f"{self.report['n_dropped_constant']} dropped (constant) | "
            f"{self.report['n_remaining']} remaining"
        )
        return self

    def transform(self, array: np.ndarray) -> np.ndarray:
        if self.keep is None:
            raise RuntimeError("Call fit() before transform()")
        array = np.asarray(array, dtype=np.float64)
        filled = np.where(np.isfinite(array), array, self.mean)
        return ((filled - self.mean) / self.scale)[:, self.keep]

    @property
    def n_features_out(self) -> int:
        return 0 if self.keep is None else int(self.keep.sum())


@dataclass
class DescriptorTransform:
    """Standardizer plus an optional PCA, fitted on training rows only.

    Use the two constructors rather than building this directly; ``transform``
    then behaves the same whichever pipeline was chosen, so the model code never
    branches on ``use_pca``.
    """

    standardizer: TrainOnlyStandardizer
    pca: PCA | None = None
    pca_variance_target: float | None = None
    fitted_on: str = ""

    @classmethod
    def fit_standardizer(
        cls,
        fp1_raw: np.ndarray,
        fp2_raw: np.ndarray,
        idx_train: np.ndarray,
    ) -> "DescriptorTransform":
        """No-PCA pipeline: z-score the full descriptor set on training rows."""
        standardizer = TrainOnlyStandardizer().fit([fp1_raw[idx_train], fp2_raw[idx_train]])
        return cls(standardizer=standardizer, fitted_on="training rows (both solvent columns)")

    @classmethod
    def fit_unique_solvent_pca(
        cls,
        df: pd.DataFrame,
        fp1_raw: np.ndarray,
        fp2_raw: np.ndarray,
        idx_train: np.ndarray,
        variance: float = 0.95,
        seed: int = SEED,
        smiles_columns: Sequence[str] = ("SMILES_1", "SMILES_2"),
    ) -> "DescriptorTransform":
        """PCA pipeline, fitted on the unique solvents of the training rows.

        Each training solvent contributes exactly one row to the PCA fit, so
        frequently measured solvents do not pull the components towards
        themselves. ``variance`` is passed to ``PCA(n_components=...)`` as a
        target explained-variance fraction.
        """
        column_1, column_2 = smiles_columns[0], smiles_columns[-1]
        train_df = df.iloc[idx_train]
        unique_smiles_train = pd.unique(train_df[[column_1, column_2]].values.ravel())

        smiles_to_row: dict[str, np.ndarray] = {}
        for row_index in idx_train:
            s1 = str(df.iloc[row_index][column_1])
            s2 = str(df.iloc[row_index][column_2])
            smiles_to_row.setdefault(s1, fp1_raw[row_index])
            smiles_to_row.setdefault(s2, fp2_raw[row_index])

        unique_matrix = np.vstack([smiles_to_row[str(s)] for s in unique_smiles_train])

        standardizer = TrainOnlyStandardizer().fit([unique_matrix])
        pca = PCA(n_components=variance, svd_solver="full", random_state=seed)
        pca.fit(standardizer.transform(unique_matrix))

        print(
            f"[DescriptorTransform] PCA on {len(unique_smiles_train)} unique training solvents | "
            f"components={pca.n_components_} | "
            f"explained variance={pca.explained_variance_ratio_.sum():.6f}"
        )
        return cls(
            standardizer=standardizer,
            pca=pca,
            pca_variance_target=variance,
            fitted_on=f"{len(unique_smiles_train)} unique training solvents",
        )

    def transform(self, array: np.ndarray) -> np.ndarray:
        standardized = self.standardizer.transform(array)
        return standardized if self.pca is None else self.pca.transform(standardized)

    def transform_pair(self, fp1_raw: np.ndarray, fp2_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.transform(fp1_raw), self.transform(fp2_raw)

    @property
    def n_features_out(self) -> int:
        if self.pca is not None:
            return int(self.pca.n_components_)
        return self.standardizer.n_features_out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(
                {
                    "fp_standardizer": self.standardizer,
                    "pca": self.pca,
                    "pca_variance_target": self.pca_variance_target,
                    "fitted_on": self.fitted_on,
                },
                handle,
            )

    @classmethod
    def load(cls, path: str | Path) -> "DescriptorTransform":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        return cls(
            standardizer=payload["fp_standardizer"],
            pca=payload.get("pca"),
            pca_variance_target=payload.get("pca_variance_target"),
            fitted_on=payload.get("fitted_on", "loaded from disk"),
        )


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #


@dataclass
class ExperimentalData:
    """The measured binary-solvent dataset.

    ``x1`` is composition normalized to a fraction, so the loader accepts both
    the 0-100 percent and the 0-1 fraction conventions that appear in the raw
    files.
    """

    df: pd.DataFrame
    x1: np.ndarray
    temperature: np.ndarray
    target: np.ndarray
    source: Path | None = None

    def __len__(self) -> int:
        return len(self.df)

    @property
    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.x1, self.temperature, self.target


@dataclass
class PretrainData:
    """The COSMO/xTB pure-solvent dataset used for pretraining."""

    df: pd.DataFrame
    x1: np.ndarray
    temperature: np.ndarray
    target: np.ndarray
    source: Path | None = None

    def __len__(self) -> int:
        return len(self.df)

    def pca_frame(self) -> pd.DataFrame:
        """A copy with ``SMILES_2`` mirrored from ``SMILES_1``.

        The pure-solvent frame has one solvent column, while the unique-solvent
        PCA expects two; mirroring keeps each chemical counted once.
        """
        frame = self.df.copy()
        frame["SMILES_2"] = frame["SMILES_1"]
        return frame


def load_experimental_data(data_path: str | Path) -> ExperimentalData:
    """Load and validate the experimental dataset.

    Raises on the problems that would otherwise surface as a silent NaN loss:
    missing columns, non-finite targets, non-positive temperatures and
    compositions that do not normalize into [0, 1].
    """
    data_path = Path(data_path)
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    missing = set(REQUIRED_EXPERIMENTAL_COLUMNS).difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    numeric = df[["LogS", "Temperature (K)", "comp_1", "comp_2"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("LogS, temperature, and composition must be finite")
    if (numeric[:, 1] <= 0).any():
        raise ValueError("Temperature (K) must be positive")

    total = numeric[:, 2] + numeric[:, 3]
    if (total <= 0).any():
        raise ValueError("Composition totals must be positive")
    x1 = (numeric[:, 2] / total).reshape(-1, 1)
    if ((x1 < 0) | (x1 > 1)).any():
        raise ValueError("Normalized composition must lie in [0, 1]")

    return ExperimentalData(
        df=df,
        x1=x1,
        temperature=numeric[:, 1:2],
        target=numeric[:, 0:1],
        source=data_path,
    )


def load_pretrain_data(
    data_path: str | Path,
    temperature_column: str = "Temperature",
    composition_scale: float = 100.0,
) -> PretrainData:
    """Load the COSMO/xTB pure-solvent dataset.

    Rows missing any of SMILES, temperature, composition or LogS are dropped and
    the index is reset, so positional indices stay valid.
    """
    data_path = Path(data_path)
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    required = {"SMILES_1", temperature_column, "comp_1", "LogS"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["SMILES_1", temperature_column, "comp_1", "LogS"]).reset_index(drop=True)

    return PretrainData(
        df=df,
        x1=(df["comp_1"].to_numpy(float) / composition_scale).reshape(-1, 1),
        temperature=df[temperature_column].to_numpy(float).reshape(-1, 1),
        target=df["LogS"].to_numpy(float).reshape(-1, 1),
        source=data_path,
    )


def holdout_indices(n_rows: int, test_size: float = 0.2, seed: int = SEED):
    """Plain random train/validation indices, used for the pretraining stage."""
    return train_test_split(np.arange(n_rows), test_size=test_size, random_state=seed)


# --------------------------------------------------------------------------- #
# Torch plumbing
# --------------------------------------------------------------------------- #


def make_loaders(
    arrays_train: Sequence[np.ndarray],
    arrays_val: Sequence[np.ndarray],
    arrays_test: Sequence[np.ndarray],
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Loaders over ``(fp1, fp2, x1, temperature, target)``.

    Only the training loader shuffles; validation and test are served as one
    full batch each, so early stopping and the reported metrics see the whole
    set at once.
    """

    def to_tensors(arrays: Sequence[np.ndarray]) -> list[torch.Tensor]:
        return [torch.tensor(np.asarray(a), dtype=torch.float32) for a in arrays]

    train_t, val_t, test_t = to_tensors(arrays_train), to_tensors(arrays_val), to_tensors(arrays_test)
    return (
        DataLoader(TensorDataset(*train_t), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(*val_t), batch_size=len(val_t[0]), shuffle=False),
        DataLoader(TensorDataset(*test_t), batch_size=len(test_t[0]), shuffle=False),
    )


def loaders_for_split(
    features: Sequence[np.ndarray],
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Slice ``features`` by the three index arrays and build the loaders."""
    sliced = [[np.asarray(a)[idx] for a in features] for idx in (idx_train, idx_val, idx_test)]
    return make_loaders(*sliced, batch_size=batch_size)
