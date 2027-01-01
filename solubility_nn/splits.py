"""Train/validation/test split strategies for solubility prediction.

This module collects the eight split strategies that were previously duplicated
across the four notebooks (``Baseline``, ``Data-Driven``, ``Hybrid model`` and
``Model Evaluation on splits``). Every strategy returns the same object, a
:class:`SplitResult`, so downstream code never has to care which one was used.

Index convention
----------------
All strategies return **positional** indices (``0 .. len(df) - 1``), suitable for
``numpy`` fancy indexing of the feature arrays and for ``df.iloc[...]``. The
original ``group_split`` in the notebooks returned ``df.index`` *labels* while
every other strategy returned positional indices; the two agree only for a
default ``RangeIndex``. Here that inconsistency is removed, so pass the dataframe
exactly as returned by the loader and index features with the arrays below.

Registry
--------
``SPLIT_STRATEGIES`` maps a short name to a zero-argument-apart-from-``df``
callable, so a runner can loop over configurations instead of copying cells::

    for name, fn in SPLIT_STRATEGIES.items():
        split = fn(df)

Strategies
----------
``random_row``
    Row-level 70/15/15 random split. Optimistic: near-duplicate rows (same
    system, neighbouring temperatures) can land on both sides.
``grouped_condition``
    Whole (temperature, composition) groups go to one side only.
``solvent_pair``
    One solvent pair is held out entirely as the test set; train/validation are
    separated with ``GroupShuffleSplit`` on symmetric mixture keys.
``temperature_extrapolation`` / ``temperature_interpolation``
    Per system, the extreme (resp. middle) temperatures are held out.
``composition_extrapolation`` / ``composition_interpolation``
    Per solvent pair, the extreme (resp. middle) compositions are held out.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SEED = 42

Mode = Literal["interpolation", "extrapolation"]

#: Columns that identify one experimental condition (system + composition).
CONDITION_COLUMNS: tuple[str, ...] = ("SMILES_1", "SMILES_2", "comp_1", "comp_2")

#: Columns that identify one binary solvent system, ignoring composition.
SYSTEM_COLUMNS: tuple[str, ...] = ("SMILES_1", "SMILES_2")


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SplitResult:
    """Indices and provenance for one train/validation/test split.

    Attributes
    ----------
    train, val, test:
        Sorted positional indices into the dataframe and feature arrays.
    name:
        Short identifier of the strategy that produced the split.
    group_keys:
        Per-row group label used by the strategy, kept so that leakage checks
        and per-group reporting can be done after the fact.
    signature:
        MD5 digest of the concatenated indices. Two runs that print the same
        signature used exactly the same split, which is what makes the numbers
        in the thesis comparable across configurations.
    """

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    name: str = "unnamed"
    group_keys: np.ndarray | None = field(default=None, repr=False)
    signature: str = ""

    def __post_init__(self) -> None:
        if not self.signature:
            object.__setattr__(self, "signature", _signature(self.train, self.val, self.test))

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": self.train.size, "val": self.val.size, "test": self.test.size}

    def summary(self) -> str:
        total = sum(self.sizes.values())
        parts = ", ".join(
            f"{k}={v} ({v / total:.1%})" if total else f"{k}={v}"
            for k, v in self.sizes.items()
        )
        return f"[{self.name}] {parts} | signature={self.signature[:8]}"

    def apply(self, *arrays: np.ndarray) -> tuple[tuple[np.ndarray, ...], ...]:
        """Slice each array into (train, val, test).

        ``(fp1_tr, fp1_va, fp1_te), (y_tr, y_va, y_te) = split.apply(fp1, y)``
        replaces the ``split_exp = lambda a: (a[idx_train], ...)`` lambda that
        was repeated in every notebook cell.
        """
        return tuple(
            (np.asarray(a)[self.train], np.asarray(a)[self.val], np.asarray(a)[self.test])
            for a in arrays
        )

    def check_disjoint(self, n_rows: int | None = None) -> None:
        """Raise if the three sets overlap or (when ``n_rows`` is given) if rows
        are missing. Cheap insurance against an off-by-one in a new strategy."""
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = np.intersect1d(getattr(self, a), getattr(self, b))
            if overlap.size:
                raise ValueError(
                    f"[{self.name}] {a} and {b} share {overlap.size} rows, e.g. {overlap[:5]}"
                )
        if n_rows is not None:
            covered = sum(self.sizes.values())
            if covered != n_rows:
                raise ValueError(
                    f"[{self.name}] covers {covered} of {n_rows} rows; "
                    "a strategy dropped rows silently"
                )

    def leakage_report(self, df: pd.DataFrame, columns: Sequence[str] = CONDITION_COLUMNS) -> dict[str, int]:
        """Count groups (by ``columns``) that appear in both train and test.

        For ``random_row`` this is expected to be large; for the grouped
        strategies it must be zero, and the thesis can quote the number.
        """
        keys = _group_keys(df, columns)
        train_groups = set(keys[self.train])
        return {
            "shared_train_test": len(train_groups & set(keys[self.test])),
            "shared_train_val": len(train_groups & set(keys[self.val])),
            "n_test_groups": len(set(keys[self.test])),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _signature(*index_arrays: np.ndarray) -> str:
    payload = np.concatenate([np.asarray(a, dtype=np.int64) for a in index_arrays])
    return hashlib.md5(payload.tobytes()).hexdigest()


def _group_keys(df: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Dataframe is missing grouping columns: {missing}")
    return df[list(columns)].astype(str).agg("|".join, axis=1).to_numpy()


def _as_sorted(indices) -> np.ndarray:
    return np.sort(np.asarray(list(indices), dtype=int))


def canonical_smiles(smiles: object) -> str:
    """Canonical SMILES, falling back to the input when RDKit cannot parse it."""
    try:
        mol = Chem.MolFromSmiles(str(smiles))
    except Exception:
        return str(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else str(smiles)


def _positions(df: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """Convert dataframe index labels to positional indices."""
    lookup = pd.Index(df.index)
    return np.asarray(lookup.get_indexer(labels), dtype=int)


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #


def random_row_split(df: pd.DataFrame, seed: int = SEED) -> SplitResult:
    """Row-level 70/15/15 random split (the original, optimistic baseline)."""
    all_indices = np.arange(len(df))
    idx_train, idx_temp = train_test_split(all_indices, test_size=0.30, random_state=seed)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed)
    return SplitResult(
        train=_as_sorted(idx_train),
        val=_as_sorted(idx_val),
        test=_as_sorted(idx_test),
        name="random_row",
        group_keys=_group_keys(df, CONDITION_COLUMNS),
    )


def grouped_condition_split(
    df: pd.DataFrame,
    seed: int = SEED,
    group_columns: Sequence[str] = ("Temperature (K)", "comp_1", "comp_2"),
    test_frac: float = 0.15,
    val_frac: float = 0.15,
) -> SplitResult:
    """Group-level split: whole (temperature, composition) groups go one way.

    Fractions are relative to the full dataset, so the result is roughly
    70/15/15 in rows while no group is ever split.
    """
    rng = np.random.default_rng(seed)
    group_keys = _group_keys(df, group_columns)

    def pick_groups(candidate_idx: np.ndarray, n_target: float):
        keys = group_keys[candidate_idx]
        unique_groups, inverse = np.unique(keys, return_inverse=True)
        counts = np.bincount(inverse)
        chosen, total = [], 0
        for g in rng.permutation(len(unique_groups)):
            if total >= n_target:
                break
            chosen.append(g)
            total += counts[g]
        mask = np.isin(inverse, chosen)
        return candidate_idx[mask], candidate_idx[~mask]

    n = len(df)
    idx_test, idx_rest = pick_groups(np.arange(n), test_frac * n)
    idx_val, idx_train = pick_groups(idx_rest, val_frac * n)

    return SplitResult(
        train=_as_sorted(idx_train),
        val=_as_sorted(idx_val),
        test=_as_sorted(idx_test),
        name="grouped_condition",
        group_keys=group_keys,
    )


def solvent_pair_split(
    df: pd.DataFrame,
    smiles_1: str,
    smiles_2: str,
    seed: int = SEED,
    val_size: float = 0.15,
) -> SplitResult:
    """Hold out one solvent pair entirely, then split train/validation by group.

    The mixture points of the ``(smiles_1, smiles_2)`` pair become the test set,
    pure-solvent rows excluded. The remaining rows are split with
    ``GroupShuffleSplit`` on symmetric ``SMILES|SMILES|composition`` keys, so the
    same mixture condition never appears in both train and validation.

    Note on ``val_size``: the notebooks used ``0.2`` in ``Baseline``,
    ``Data-Driven`` and ``Hybrid model`` and ``0.15`` in
    ``Model Evaluation on splits``. The default here is ``0.15``; pass ``0.2``
    to reproduce the three earlier notebooks exactly.
    """
    target_1 = canonical_smiles(smiles_1)
    target_2 = canonical_smiles(smiles_2)

    s1 = df["SMILES_1"].apply(canonical_smiles)
    s2 = df["SMILES_2"].apply(canonical_smiles)

    is_pair = ((s1 == target_1) & (s2 == target_2)) | ((s1 == target_2) & (s2 == target_1))
    is_pure = df["comp_1"].isin([0, 1.0, 100])
    mask_test = (is_pair & ~is_pure).to_numpy()

    if not mask_test.any():
        raise ValueError(
            f"No mixture rows found for the pair ({smiles_1}, {smiles_2}); "
            "check the SMILES or the comp_1 scale (0-1 vs 0-100)"
        )

    positions = np.arange(len(df))
    idx_test = positions[mask_test]
    remaining = positions[~mask_test]
    df_remaining = df.iloc[remaining]

    smiles_sorted = np.sort(df_remaining[["SMILES_1", "SMILES_2"]].values.astype(str), axis=1)
    groups = (
        smiles_sorted[:, 0]
        + "|"
        + smiles_sorted[:, 1]
        + "|"
        + df_remaining["comp_1"].astype(str).to_numpy()
    )

    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_rel, val_rel = next(gss.split(df_remaining, groups=groups))

    all_groups = np.empty(len(df), dtype=object)
    all_groups[remaining] = groups
    all_groups[idx_test] = "held_out_pair"

    return SplitResult(
        train=_as_sorted(remaining[train_rel]),
        val=_as_sorted(remaining[val_rel]),
        test=_as_sorted(idx_test),
        name="solvent_pair",
        group_keys=all_groups,
    )


def temperature_holdout_split(
    df: pd.DataFrame,
    mode: Mode = "extrapolation",
    min_points: int = 6,
) -> SplitResult:
    """Hold out temperatures within each experimental condition.

    For every (system, composition) group with at least ``min_points``
    measurements the rows are ordered by temperature and then

    * ``extrapolation``: the two extremes go to test, the next two to validation;
    * ``interpolation``: the middle point goes to test, its neighbour to validation.

    Groups with fewer points stay entirely in train.
    """
    _require_mode(mode)
    group_keys = _group_keys(df, CONDITION_COLUMNS)
    temperatures = df["Temperature (K)"].to_numpy(float)
    train, val, test = [], [], []

    for group in np.unique(group_keys):
        indices = np.flatnonzero(group_keys == group)
        order = indices[np.argsort(temperatures[indices], kind="stable")]
        n = len(order)
        if n < min_points:
            train.extend(order.tolist())
            continue

        if mode == "extrapolation":
            test_positions = {0, n - 1}
            val_positions = {1, n - 2}
        else:
            test_positions = {n // 2}
            val_positions = {n // 2 - 1}

        for position, index in enumerate(order):
            if position in test_positions:
                test.append(int(index))
            elif position in val_positions:
                val.append(int(index))
            else:
                train.append(int(index))

    return SplitResult(
        train=_as_sorted(train),
        val=_as_sorted(val),
        test=_as_sorted(test),
        name=f"temperature_{mode}",
        group_keys=group_keys,
    )


def composition_holdout_split(
    df: pd.DataFrame,
    mode: Mode = "extrapolation",
    min_compositions: int = 5,
) -> SplitResult:
    """Hold out compositions within each binary solvent system.

    Unlike the temperature variant this works on the *unique composition values*
    of a system, not on rows, so every temperature measured at a held-out
    composition is held out together.

    * ``extrapolation``: the lowest and highest composition go to test, the next
      tier in from each end goes to validation.
    * ``interpolation``: the middle composition goes to test, its two neighbours
      go to validation.

    Systems with fewer than ``min_compositions`` distinct compositions stay
    entirely in train.
    """
    _require_mode(mode)
    group_keys = _group_keys(df, SYSTEM_COLUMNS)
    compositions = df["comp_1"].to_numpy(float)
    train, val, test = [], [], []

    for group in np.unique(group_keys):
        indices = np.flatnonzero(group_keys == group)
        unique_comps = np.sort(np.unique(compositions[indices]))
        n_comps = len(unique_comps)

        if n_comps < min_compositions:
            train.extend(indices.tolist())
            continue

        if mode == "extrapolation":
            test_comps = {unique_comps[0], unique_comps[-1]}
            val_comps = {unique_comps[1], unique_comps[-2]}
        else:
            mid = n_comps // 2
            test_comps = {unique_comps[mid]}
            val_comps = {unique_comps[mid - 1], unique_comps[mid + 1]}

        for index in indices:
            composition = compositions[index]
            if composition in test_comps:
                test.append(int(index))
            elif composition in val_comps:
                val.append(int(index))
            else:
                train.append(int(index))

    return SplitResult(
        train=_as_sorted(train),
        val=_as_sorted(val),
        test=_as_sorted(test),
        name=f"composition_{mode}",
        group_keys=group_keys,
    )


def _require_mode(mode: str) -> None:
    if mode not in {"interpolation", "extrapolation"}:
        raise ValueError("mode must be 'interpolation' or 'extrapolation'")


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

#: Strategies that need nothing but the dataframe, for config-driven runs.
#: ``solvent_pair`` is deliberately absent because it needs the pair to hold
#: out; build it with :func:`make_solvent_pair_strategy`.
SPLIT_STRATEGIES = {
    "random_row": random_row_split,
    "grouped_condition": grouped_condition_split,
    "temperature_extrapolation": lambda df: temperature_holdout_split(df, "extrapolation"),
    "temperature_interpolation": lambda df: temperature_holdout_split(df, "interpolation"),
    "composition_extrapolation": lambda df: composition_holdout_split(df, "extrapolation"),
    "composition_interpolation": lambda df: composition_holdout_split(df, "interpolation"),
}


def make_solvent_pair_strategy(smiles_1: str, smiles_2: str, val_size: float = 0.15):
    """Return a ``df -> SplitResult`` callable for one held-out solvent pair."""

    def strategy(df: pd.DataFrame) -> SplitResult:
        return solvent_pair_split(df, smiles_1, smiles_2, val_size=val_size)

    strategy.__name__ = "solvent_pair_split"
    return strategy


def get_split(df: pd.DataFrame, name: str, **kwargs) -> SplitResult:
    """Look up a strategy by name and run it, validating the result."""
    if name not in SPLIT_STRATEGIES:
        raise KeyError(f"Unknown split '{name}'. Known: {sorted(SPLIT_STRATEGIES)}")
    strategy = SPLIT_STRATEGIES[name]
    split = strategy(df, **kwargs) if kwargs else strategy(df)
    split.check_disjoint()
    return split
