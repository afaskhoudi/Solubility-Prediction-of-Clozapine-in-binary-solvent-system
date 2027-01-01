"""Network architectures, the van 't Hoff output layer, and the training loop.

The notebooks contained six "data-driven" architectures (``Baseline`` and
``Data-Driven``) and one physics-informed architecture (``Hybrid model``,
``Model Evaluation on splits``). Here each architecture is built once and the
physics output is a flag, so the thesis' configuration grid becomes a loop
rather than a stack of near-identical cells.

Architectures
-------------
Every architecture takes the two solvent descriptor vectors ``fp1``, ``fp2``,
the composition ``x1`` and the temperature, and differs only in *where*
composition mixing happens:

``weighted_concat``
    Concatenate the composition-weighted descriptors, ``[x1*fp1, x2*fp2]``.
``concat_composition``
    Concatenate raw descriptors and the composition as a plain input.
``weighted_sum``
    Mix the descriptors themselves, ``x1*fp1 + x2*fp2``. This is the
    architecture the thesis' hybrid results use.
``pure_component_mixing``
    Encode each pure solvent with shared weights, then mix the latent vectors.
``weighted_embedding``
    Identical topology to ``pure_component_mixing``; kept under its own name
    because both appear in the notebooks and in the thesis text.
``order_invariant``
    Shared encoder, both concatenation orders through the same head, averaged,
    so swapping solvent 1 and 2 cannot change the prediction.

Output layer
------------
``physics=False``
    The network maps straight to LogS, with temperature as an input feature.
``physics=True``
    The network predicts the two van 't Hoff coefficients and LogS is computed
    as ``A + B / T``. ``A`` and ``B`` are squashed into physically sensible
    ranges with a sigmoid, so the fitted enthalpy keeps the right sign. Note
    that temperature then enters only through the van 't Hoff relation and not
    as an input feature, exactly as in the notebooks.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "Tanh": nn.Tanh,
    "ReLU": nn.ReLU,
    "Sigmoid": nn.Sigmoid,
    "ELU": nn.ELU,
}


def initialize_weights(module: nn.Module) -> None:
    """Xavier-uniform weights and a small constant bias, as in the notebooks."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.constant_(module.bias, 0.01)


def generate_mlp(
    n_input: int,
    hidden_layers: Sequence[int],
    n_out: int,
    dropout: float = 0.1,
    activation: str = "Tanh",
) -> nn.Sequential:
    """Plain MLP. Dropout sits between hidden layers only, never on the output."""
    if activation not in ACTIVATIONS:
        raise KeyError(f"Unknown activation '{activation}'. Known: {sorted(ACTIVATIONS)}")
    sizes = [n_input, *hidden_layers, n_out]
    layers: list[nn.Module] = []
    for index, (left, right) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(left, right))
        if index < len(sizes) - 2:
            layers.extend([ACTIVATIONS[activation](), nn.Dropout(dropout)])
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------- #
# Output layer
# --------------------------------------------------------------------------- #


class VantHoffOutput(nn.Module):
    """Map a latent vector to bounded van 't Hoff coefficients ``(A, B)``.

    ``LogS = A + B / T``. ``A`` is bounded to ``[2, 10]`` and ``B`` to
    ``[-3200, -150]``, which keeps the implied dissolution enthalpy positive and
    of a realistic magnitude; without the bounds the network can fit the
    training range with an unphysical pair and then extrapolate nonsensically in
    temperature.
    """

    def __init__(
        self,
        n_latent: int,
        hidden_layers: Sequence[int] = (16,),
        dropout: float = 0.1,
        activation: str = "Tanh",
        a_bounds: tuple[float, float] = (2.0, 10.0),
        b_bounds: tuple[float, float] = (-3200.0, -150.0),
    ):
        super().__init__()
        self.head = generate_mlp(n_latent, hidden_layers, 2, dropout, activation)
        self.a_min, self.a_max = a_bounds
        self.b_min, self.b_max = b_bounds

    def coefficients(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.head(latent)
        a = torch.sigmoid(raw[:, 0:1]) * (self.a_max - self.a_min) + self.a_min
        b = torch.sigmoid(raw[:, 1:2]) * (self.b_max - self.b_min) + self.b_min
        return a, b

    def forward(self, latent: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        a, b = self.coefficients(latent)
        return a + b / temperature.reshape(-1, 1)


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #


class SolubilityModel(nn.Module):
    """Base class: mixing in ``mix()``, output layer handled here.

    Subclasses implement :meth:`mix` and declare ``mix_is_latent``. When the
    mixed representation is still descriptor-level, a trunk compresses it to
    ``n_latent`` before the van 't Hoff head; when mixing already happens in a
    learned latent space, the head is applied directly.
    """

    mix_is_latent: bool = False

    def __init__(
        self,
        n_desc: int,
        physics: bool = False,
        hidden_layers: Sequence[int] = (64, 32),
        n_latent: int = 16,
        head_hidden: Sequence[int] = (16,),
        dropout: float = 0.1,
        activation: str = "Tanh",
    ):
        super().__init__()
        self.n_desc = n_desc
        self.physics = physics
        self.hidden_layers = tuple(hidden_layers)
        self.n_latent = n_latent
        self.head_hidden = tuple(head_hidden)
        self.dropout = dropout
        self.activation = activation

    def _build_output(self, mixed_dim: int) -> None:
        """Create the layers after mixing. Call at the end of ``__init__``."""
        if self.physics:
            if self.mix_is_latent:
                self.trunk = nn.Identity()
                latent_dim = mixed_dim
            else:
                self.trunk = generate_mlp(
                    mixed_dim, self.hidden_layers, self.n_latent, self.dropout, self.activation
                )
                latent_dim = self.n_latent
            self.output = VantHoffOutput(
                latent_dim, self.head_hidden, self.dropout, self.activation
            )
        else:
            self.trunk = nn.Identity()
            # Temperature is an input feature in the data-driven variants.
            regressor_hidden = self.head_hidden if self.mix_is_latent else self.hidden_layers
            self.output = generate_mlp(
                mixed_dim + 1, regressor_hidden, 1, self.dropout, self.activation
            )
        self.apply(initialize_weights)

    def mix(self, fp1: torch.Tensor, fp2: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        fp1: torch.Tensor,
        fp2: torch.Tensor,
        x1: torch.Tensor,
        temperature: torch.Tensor,
    ) -> torch.Tensor:
        mixed = self.mix(fp1, fp2, x1)
        if self.physics:
            return self.output(self.trunk(mixed), temperature)
        return self.output(torch.cat([mixed, temperature.reshape(-1, 1)], dim=1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def coefficients(
        self, fp1: torch.Tensor, fp2: torch.Tensor, x1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Van 't Hoff ``(A, B)`` for each row; physics models only.

        Useful for chapter 4: the fitted ``B`` can be compared with the van 't
        Hoff slopes in ``vant_hoff_fits.py``.
        """
        if not self.physics:
            raise RuntimeError("coefficients() is only defined for physics=True models")
        return self.output.coefficients(self.trunk(self.mix(fp1, fp2, x1)))


class WeightedConcatModel(SolubilityModel):
    """Concatenate composition-weighted descriptors: ``[x1*fp1, x2*fp2]``."""

    def __init__(self, n_desc: int, physics: bool = False, **kwargs):
        super().__init__(n_desc, physics, **kwargs)
        self._build_output(n_desc * 2)

    def mix(self, fp1, fp2, x1):
        return torch.cat([fp1 * x1, fp2 * (1.0 - x1)], dim=1)


class ConcatCompositionModel(SolubilityModel):
    """Concatenate raw descriptors with the explicit composition fraction."""

    def __init__(self, n_desc: int, physics: bool = False, **kwargs):
        super().__init__(n_desc, physics, **kwargs)
        self._build_output(n_desc * 2 + 1)

    def mix(self, fp1, fp2, x1):
        return torch.cat([fp1, fp2, x1], dim=1)


class WeightedSumModel(SolubilityModel):
    """Mix the descriptors themselves: ``x1*fp1 + x2*fp2``.

    With ``physics=True`` this is the hybrid network used for the thesis
    results: mixed descriptors, a ``[64, 32] -> 16`` trunk, then the van 't Hoff
    head.
    """

    def __init__(self, n_desc: int, physics: bool = False, **kwargs):
        super().__init__(n_desc, physics, **kwargs)
        self._build_output(n_desc)

    def mix(self, fp1, fp2, x1):
        return x1 * fp1 + (1.0 - x1) * fp2


class PureComponentMixingModel(SolubilityModel):
    """Encode each pure solvent with shared weights, then mix the latents."""

    mix_is_latent = True

    def __init__(self, n_desc: int, physics: bool = False, **kwargs):
        super().__init__(n_desc, physics, **kwargs)
        self.solvent_encoder = generate_mlp(
            n_desc, self.hidden_layers, self.n_latent, self.dropout, self.activation
        )
        self._build_output(self.n_latent)

    def mix(self, fp1, fp2, x1):
        z1 = self.solvent_encoder(fp1)
        z2 = self.solvent_encoder(fp2)
        return x1 * z1 + (1.0 - x1) * z2


class WeightedEmbeddingModel(PureComponentMixingModel):
    """Same topology as :class:`PureComponentMixingModel`.

    The notebooks defined both, with different wording but identical layers and
    parameter counts, so they are the same model. Kept as an alias so the
    thesis' naming still resolves; do not report them as two architectures.
    """


class OrderInvariantConcatModel(SolubilityModel):
    """Shared encoder, both solvent orders through one head, averaged.

    Averaging over the two concatenation orders makes the prediction exactly
    invariant to swapping solvent 1 and solvent 2, which the dataset's arbitrary
    column order would otherwise leak into the model.
    """

    def __init__(self, n_desc: int, physics: bool = False, **kwargs):
        super().__init__(n_desc, physics, **kwargs)
        self.solvent_encoder = generate_mlp(
            n_desc, self.hidden_layers, self.n_latent, self.dropout, self.activation
        )
        self.mix_is_latent = True
        self._build_output(self.n_latent * 2)

    def mix(self, fp1, fp2, x1):  # pragma: no cover - forward() overrides the flow
        e1 = self.solvent_encoder(fp1) * x1
        e2 = self.solvent_encoder(fp2) * (1.0 - x1)
        return torch.cat([e1, e2], dim=1)

    def forward(self, fp1, fp2, x1, temperature):
        e1 = self.solvent_encoder(fp1) * x1
        e2 = self.solvent_encoder(fp2) * (1.0 - x1)
        t = temperature.reshape(-1, 1)
        if self.physics:
            out_12 = self.output(self.trunk(torch.cat([e1, e2], dim=1)), t)
            out_21 = self.output(self.trunk(torch.cat([e2, e1], dim=1)), t)
        else:
            out_12 = self.output(torch.cat([e1, e2, t], dim=1))
            out_21 = self.output(torch.cat([e2, e1, t], dim=1))
        return 0.5 * (out_12 + out_21)


ARCHITECTURES: dict[str, type[SolubilityModel]] = {
    "weighted_concat": WeightedConcatModel,
    "concat_composition": ConcatCompositionModel,
    "weighted_sum": WeightedSumModel,
    "pure_component_mixing": PureComponentMixingModel,
    "weighted_embedding": WeightedEmbeddingModel,
    "order_invariant": OrderInvariantConcatModel,
}


def build_model(n_desc: int, architecture: str = "weighted_sum", physics: bool = False, **kwargs):
    """Instantiate one architecture by name."""
    if architecture not in ARCHITECTURES:
        raise KeyError(f"Unknown architecture '{architecture}'. Known: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[architecture](n_desc, physics=physics, **kwargs)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def forward_batch(model: nn.Module, batch: Sequence[torch.Tensor]) -> torch.Tensor:
    """Call the model on a ``(fp1, fp2, x1, temperature, target)`` batch."""
    return model(batch[0], batch[1], batch[2], batch[3])


@dataclass
class TrainingHistory:
    """Loss curves and the epoch the restored weights came from."""

    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_epoch: int = 0
    last_epoch: int = 0
    stopped_early: bool = False

    def to_dict(self) -> dict:
        return {
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "last_epoch": self.last_epoch,
            "stopped_early": self.stopped_early,
        }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    forward: Callable[[nn.Module, Sequence[torch.Tensor]], torch.Tensor] = forward_batch,
    max_epochs: int = 600,
    patience: int = 50,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    device: torch.device = DEVICE,
    verbose_every: int = 50,
) -> TrainingHistory:
    """Adam + MSE with early stopping on validation loss.

    The weights of the best validation epoch are restored before returning, so
    the metrics reported afterwards belong to the selected model and not to the
    last epoch.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    history = TrainingHistory()
    best_state, wait = None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = [x.to(device) for x in batch]
            optimizer.zero_grad()
            loss = criterion(forward(model, batch), batch[-1])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch[-1])
        train_loss = total_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            batch = [x.to(device) for x in next(iter(val_loader))]
            val_loss = criterion(forward(model, batch), batch[-1]).item()

        history.train_losses.append(train_loss)
        history.val_losses.append(val_loss)
        history.last_epoch = epoch

        if val_loss < history.best_val_loss:
            history.best_val_loss = val_loss
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                history.stopped_early = True
                break

        if verbose_every and epoch % verbose_every == 0:
            print(f"Epoch {epoch:4d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

    if best_state is None:
        raise RuntimeError("No valid validation loss was observed")
    model.load_state_dict(best_state)
    return history


def predict(
    model: nn.Module,
    loader: DataLoader,
    forward: Callable[[nn.Module, Sequence[torch.Tensor]], torch.Tensor] = forward_batch,
    device: torch.device = DEVICE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_pred)`` as flat arrays in LogS units."""
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = [x.to(device) for x in batch]
            predictions.append(forward(model, batch).detach().cpu().numpy().ravel())
            targets.append(batch[-1].detach().cpu().numpy().ravel())
    return np.concatenate(targets), np.concatenate(predictions)


# --------------------------------------------------------------------------- #
# Checkpoints and transfer
# --------------------------------------------------------------------------- #


def save_checkpoint(model: SolubilityModel, path: str | Path, seed: int = SEED, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "n_desc": model.n_desc,
                "physics": model.physics,
                "architecture": type(model).__name__,
                "hidden_layers": model.hidden_layers,
                "n_latent": model.n_latent,
            },
            "seed": seed,
            **extra,
        },
        path,
    )


def load_pretrained_weights(model: SolubilityModel, path: str | Path, strict: bool = True) -> SolubilityModel:
    """Load a pretraining checkpoint into a fine-tuning model.

    The whole network is transferred and nothing is frozen, which is what the
    notebooks did. The descriptor dimension must match, so the fine-tuning run
    has to reuse the pretraining PCA space
    (:meth:`data.DescriptorTransform.load`); otherwise this raises instead of
    silently training from scratch.
    """
    checkpoint = torch.load(Path(path), map_location=DEVICE, weights_only=False)
    saved_n_desc = checkpoint.get("model_config", {}).get("n_desc")
    if saved_n_desc is not None and saved_n_desc != model.n_desc:
        raise ValueError(
            f"Checkpoint was trained on {saved_n_desc} descriptor features but this model "
            f"expects {model.n_desc}. Reuse the pretraining DescriptorTransform."
        )
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
