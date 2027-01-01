"""Metrics, results tables and figures.

The notebooks computed R², RMSE and MAE inline and drew one parity figure per
cell. Here the metric definitions live in one place, a whole run collapses to a
single row of a results table, and the figures are produced from that same
data, so a number in chapter 4 and the number on the figure cannot drift apart.

The parity figure keeps the layout and the colours of the notebook figures
(blue/orange/green for train/validation/test, a combined panel followed by one
panel per split) so that figures regenerated from this package sit beside the
ones already in the thesis without looking out of place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # a notebook can override this; scripts need no display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SPLIT_COLORS = {"Train": "tab:blue", "Val": "tab:orange", "Test": "tab:green"}
SPLIT_ORDER = ("Train", "Val", "Test")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def metrics(y_true, y_pred) -> dict[str, float]:
    """R², RMSE and MAE in LogS units, plus bias and worst-case error.

    ``r2`` is NaN when the true values are constant, which happens for a split
    that holds a single temperature series; reporting NaN is more honest than
    the 0.0 a library would return.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        return {"n": 0, "r2": np.nan, "rmse": np.nan, "mae": np.nan, "bias": np.nan, "max_error": np.nan}

    residual = y_true - y_pred
    denominator = np.sum((y_true - y_true.mean()) ** 2)
    r2 = np.nan if denominator == 0 else 1.0 - np.sum(residual**2) / denominator
    return {
        "n": int(y_true.size),
        "r2": float(r2),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "bias": float(np.mean(residual)),
        "max_error": float(np.max(np.abs(residual))),
    }


@dataclass
class RunResult:
    """Everything one configuration produced, ready to be written out as a row."""

    config: Mapping[str, object]
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    extra: dict[str, object] = field(default_factory=dict)

    def metrics_by_split(self) -> dict[str, dict[str, float]]:
        return {name: metrics(*pair) for name, pair in self.predictions.items()}

    def to_row(self) -> dict[str, object]:
        """One flat row: config columns, then ``train_r2``, ``test_rmse``, ..."""
        row: dict[str, object] = dict(self.config)
        for split_name, split_metrics in self.metrics_by_split().items():
            prefix = split_name.lower()
            for key, value in split_metrics.items():
                row[f"{prefix}_{key}"] = value
        row.update(self.extra)
        return row

    def summary(self) -> str:
        lines = []
        for name in SPLIT_ORDER:
            if name not in self.predictions:
                continue
            m = metrics(*self.predictions[name])
            lines.append(
                f"{name:<6}| n={m['n']:<5} R²={m['r2']:.4f} RMSE={m['rmse']:.4f} "
                f"MAE={m['mae']:.4f} bias={m['bias']:+.4f}"
            )
        return "\n".join(lines)


def results_table(results: Sequence[RunResult]) -> pd.DataFrame:
    """Collect runs into one dataframe, ordered by test RMSE where available."""
    frame = pd.DataFrame([r.to_row() for r in results])
    if "test_rmse" in frame.columns:
        frame = frame.sort_values("test_rmse", kind="stable").reset_index(drop=True)
    return frame


def write_results(results: Sequence[RunResult], path: str | Path, append: bool = False) -> Path:
    """Write (or extend) the results CSV.

    Appending keeps earlier configurations when a sweep is run in pieces; the
    columns are unioned, so adding a new config field later does not corrupt the
    file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = results_table(results)
    if append and path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)
    print(f"[results] {len(frame)} rows -> {path}")
    return path


def predictions_frame(
    result: RunResult,
    df: pd.DataFrame | None = None,
    indices: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Long-format predictions, optionally joined back to the source rows.

    With ``df`` and ``indices`` the output carries temperature, composition and
    SMILES next to each prediction, which is what per-system figures and error
    tables in chapter 4 need.
    """
    frames = []
    for split_name, (y_true, y_pred) in result.predictions.items():
        part = pd.DataFrame(
            {
                "split": split_name,
                "y_true": np.asarray(y_true).ravel(),
                "y_pred": np.asarray(y_pred).ravel(),
            }
        )
        part["residual"] = part["y_true"] - part["y_pred"]
        if df is not None and indices is not None and split_name in indices:
            source = df.iloc[np.asarray(indices[split_name])].reset_index(drop=True)
            part = pd.concat([source, part], axis=1)
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def _shared_limits(values: Sequence[np.ndarray], pad_fraction: float = 0.05) -> tuple[float, float]:
    stacked = np.concatenate([np.asarray(v).ravel() for v in values])
    low, high = float(stacked.min()), float(stacked.max())
    pad = pad_fraction * (high - low or 1.0)
    return low - pad, high + pad


def plot_parity(
    predictions: Mapping[str, tuple[np.ndarray, np.ndarray]],
    save_path: str | Path | None = None,
    title: str = "Parity plot",
    dpi: int = 300,
):
    """Combined parity panel plus one panel per split, in LogS units.

    ``predictions`` is ``{"Train": (y_true, y_pred), ...}``. Axes share one
    square range so that distance from the diagonal is comparable between
    panels. Returns the figure; pass ``save_path`` to also write it.
    """
    names = [n for n in SPLIT_ORDER if n in predictions] + [
        n for n in predictions if n not in SPLIT_ORDER
    ]
    limits = _shared_limits([v for name in names for v in predictions[name]])

    fig, axes = plt.subplots(1, len(names) + 1, figsize=(5 * (len(names) + 1), 5))
    axes = np.atleast_1d(axes)

    combined = axes[0]
    for name in names:
        y_true, y_pred = predictions[name]
        combined.scatter(y_true, y_pred, s=40, alpha=0.5, color=SPLIT_COLORS.get(name), label=name)
    combined.plot(limits, limits, "k--", lw=1)
    combined.set(xlim=limits, ylim=limits)
    combined.set_xlabel("Experimental LogS", fontsize=18)
    combined.set_ylabel("Predicted LogS", fontsize=18)
    combined.set_aspect("equal")
    combined.legend()

    for ax, name in zip(axes[1:], names):
        y_true, y_pred = predictions[name]
        m = metrics(y_true, y_pred)
        ax.scatter(y_true, y_pred, s=12, alpha=0.5, color=SPLIT_COLORS.get(name))
        ax.plot(limits, limits, "k--", lw=1)
        ax.set(
            xlim=limits,
            ylim=limits,
            xlabel="Experimental LogS",
            ylabel="Predicted LogS",
            title=f"{name} (n={m['n']})",
        )
        ax.set_aspect("equal")
        ax.text(
            0.05,
            0.95,
            f"R² = {m['r2']:.3f}\nRMSE = {m['rmse']:.3f}\nMAE = {m['mae']:.3f}",
            transform=ax.transAxes,
            va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        _save(fig, save_path, dpi)
    return fig


def plot_loss_curves(
    history,
    save_path: str | Path | None = None,
    title: str = "Training history",
    dpi: int = 300,
):
    """Training and validation loss against epoch, with the selected epoch marked.

    ``history`` is a :class:`model.TrainingHistory` or any object with
    ``train_losses``, ``val_losses`` and ``best_epoch``. The marker makes early
    stopping visible, which is worth showing when a configuration stops after 60
    epochs and another runs the full 600.
    """
    def field_of(name, default):
        if isinstance(history, Mapping):
            return history.get(name, default)
        return getattr(history, name, default)

    train_losses = list(field_of("train_losses", []))
    val_losses = list(field_of("val_losses", []))
    best_epoch = int(field_of("best_epoch", 0) or 0)

    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = np.arange(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train", color=SPLIT_COLORS["Train"])
    ax.plot(epochs[: len(val_losses)], val_losses, label="Validation", color=SPLIT_COLORS["Val"])
    if best_epoch:
        ax.axvline(best_epoch, color="grey", ls="--", lw=1)
        ax.annotate(
            f"best epoch {best_epoch}",
            xy=(best_epoch, max(val_losses) if val_losses else 0),
            xytext=(4, -4),
            textcoords="offset points",
            fontsize=9,
            color="grey",
            va="top",
        )
    ax.set(xlabel="Epoch", ylabel="MSE loss", yscale="log", title=title)
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        _save(fig, save_path, dpi)
    return fig


def plot_residuals(
    frame: pd.DataFrame,
    x: str = "Temperature (K)",
    save_path: str | Path | None = None,
    title: str = "Residuals",
    dpi: int = 300,
):
    """Residuals against temperature or composition, coloured by split.

    A physics-informed model should leave no slope here: a visible trend against
    temperature means the van 't Hoff form is absorbing error it should not.
    Build ``frame`` with :func:`predictions_frame`.
    """
    if x not in frame.columns:
        raise ValueError(f"Column '{x}' is not in the predictions frame; pass df and indices to predictions_frame")

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, part in frame.groupby("split"):
        ax.scatter(part[x], part["residual"], s=14, alpha=0.5, color=SPLIT_COLORS.get(name), label=name)
    ax.axhline(0.0, color="k", ls="--", lw=1)
    ax.set(xlabel=x, ylabel="Experimental − Predicted LogS", title=title)
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        _save(fig, save_path, dpi)
    return fig


def plot_split_comparison(
    frame: pd.DataFrame,
    metric: str = "test_rmse",
    label_column: str = "config",
    save_path: str | Path | None = None,
    title: str | None = None,
    dpi: int = 300,
):
    """Horizontal bars of one metric across configurations, best at the top.

    This is the figure that replaces reading eight cell outputs by hand: it
    takes the results table written by :func:`write_results`.
    """
    if metric not in frame.columns:
        raise ValueError(f"'{metric}' is not a column of the results table")
    ordered = frame.sort_values(metric, ascending=False, kind="stable")
    labels = (
        ordered[label_column].astype(str)
        if label_column in ordered.columns
        else ordered.index.astype(str)
    )

    fig, ax = plt.subplots(figsize=(7, 0.45 * len(ordered) + 1.5))
    positions = np.arange(len(ordered))
    ax.barh(positions, ordered[metric], color="tab:blue", alpha=0.85)
    ax.set_yticks(positions, labels, fontsize=9)
    ax.set_xlabel(metric.replace("_", " "))
    ax.set_title(title or f"{metric.replace('_', ' ')} by configuration")
    for position, value in zip(positions, ordered[metric]):
        if np.isfinite(value):
            ax.annotate(f"{value:.3f}", (value, position), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8)
    fig.tight_layout()
    if save_path is not None:
        _save(fig, save_path, dpi)
    return fig


def _save(fig, save_path: str | Path, dpi: int) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {save_path}")
