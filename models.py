"""Forecasters, the shared training loop, and prediction metrics.

`mlp` has `gcn`'s trunk and parameter shapes with no edges, so that pair differs
only by the graph and not by capacity. `sage` has twice the per-layer parameters,
so read the graph effect off `gcn` against `mlp`, never off `sage`. `tgru` is
`stgcn` without edges: the matched pair for the spatiotemporal comparison.
`treatment_mlp` and `treatment_gcn` are the same matched pair with one outcome
head per exposure state.

PyG convolutions act on the second-to-last dimension, so a whole batch of window
snapshots shares one `edge_index` and runs in a single call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torch_geometric.nn import GCNConv, SAGEConv

from data import BIN_MINUTES
from events import EXPOSURES, WEEK_SLOTS, Windows


def resolve_device(choice: str = "cpu") -> torch.device:
    """`auto` picks cuda, then mps, then cpu."""
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def on_device(batch: dict, device: torch.device) -> dict:
    """`origin` stays put, since only indexing uses it."""
    return {k: v.to(device) if k != "origin" else v for k, v in batch.items()}


def masked_error(pred: Tensor, y: Tensor, mask: Tensor) -> Tensor:
    """Error at masked-in cells, zero elsewhere. Selected rather than
    multiplied: a NaN at a masked-out cell would poison the whole sum."""
    return torch.where(mask, pred - y, torch.zeros((), dtype=pred.dtype))


def masked_loss(pred: Tensor, y: Tensor, mask: Tensor, power: int = 1) -> Tensor:
    count = mask.sum()
    error = masked_error(pred, y, mask).abs().pow(power)
    return error.sum() / count if count else (pred * 0).sum()


LOSSES = {"mae": 1, "mse": 2}


def last_observed(x: Tensor, x_mask: Tensor) -> Tensor:
    """Most recent observed speed per road, `[batch, roads]`; zero if never seen."""
    speed = x[..., 0]
    newest = x_mask.shape[1] - 1 - torch.flip(x_mask, [1]).float().argmax(dim=1)
    value = speed.gather(1, newest.unsqueeze(1)).squeeze(1)
    return torch.where(x_mask.any(dim=1), value, torch.zeros_like(value))


class Persistence:
    """Carry the most recent observed speed across the horizon."""

    def __init__(self, data: Windows):
        self.horizon = data.horizon

    def fit(self, data: Windows) -> Persistence:
        return self

    @torch.no_grad()
    def predict(self, batch: dict[str, Tensor]) -> Tensor:
        held = last_observed(batch["x"], batch["x_mask"])
        return held.unsqueeze(1).expand(-1, self.horizon, -1)


class HistoricalMean:
    """Mean speed for that road at that slot of the week."""

    def __init__(self, data: Windows):
        self.horizon, self.slot = data.horizon, data.slot
        self.table: Tensor | None = None

    def fit(self, data: Windows) -> HistoricalMean:
        values = data.values.numpy()
        steps = np.arange(1, self.horizon + 1)
        bins = np.unique((data.origins.numpy()[:, None] + steps).ravel())
        # Crash-free cells only: otherwise the no-accident table contains the accident.
        seen = np.isfinite(values[bins]) & data.clean.numpy()[bins]
        filled = np.where(seen, values[bins], 0.0)
        slots = data.slot.numpy()[bins]
        total = np.zeros((WEEK_SLOTS, values.shape[1]))
        count = np.zeros_like(total)
        np.add.at(total, slots, filled)
        np.add.at(count, slots, seen)
        # Slots never observed crash-free fall back to the overall crash-free mean.
        overall = filled.sum() / max(seen.sum(), 1)
        table = np.divide(total, count, out=np.full_like(total, overall), where=count > 0)
        self.table = torch.from_numpy(data.encode(table).astype("float32"))
        return self

    @torch.no_grad()
    def predict(self, batch: dict[str, Tensor]) -> Tensor:
        steps = torch.arange(1, self.horizon + 1)
        bins = batch["origin"].unsqueeze(1) + steps.unsqueeze(0)
        return self.table[self.slot[bins]]


class _NoGraph(nn.Linear):
    """Stand-in for a convolution that ignores the edges."""

    def forward(self, x: Tensor, edge_index: Tensor | None = None) -> Tensor:
        return super().forward(x)


class Forecaster(nn.Module):
    """Per-road encoder over the flattened history, message passing, horizon head."""

    def __init__(
        self,
        data: Windows,
        hidden: int = 64,
        layers: int = 2,
        conv: type[nn.Module] = GCNConv,
        dropout: float = 0.1,
    ):
        super().__init__()
        # +1 channel for the observation mask, so a gap is explicit to the model.
        self.encoder = nn.Linear(data.history * (data.num_features + 1), hidden)
        self.layers = nn.ModuleList(conv(hidden, hidden) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, data.horizon)

    def trunk(self, x: Tensor, x_mask: Tensor, edge_index: Tensor) -> Tensor:
        """Pre-treatment representation per road, `[batch, roads, hidden]`."""
        batch, _, roads, _ = x.shape
        features = torch.cat([x, x_mask.unsqueeze(-1).to(x.dtype)], dim=-1)
        flat = features.permute(0, 2, 1, 3).reshape(batch, roads, -1)
        h = torch.relu(self.encoder(flat))
        for layer in self.layers:
            h = h + self.dropout(torch.relu(layer(h, edge_index)))
        return h

    def forward(self, x: Tensor, x_mask: Tensor, edge_index: Tensor) -> Tensor:
        return self.head(self.trunk(x, x_mask, edge_index)).permute(0, 2, 1)


class SpatioTemporal(nn.Module):
    """Per-bin encoder, a GRU down the history, message passing, horizon head.

    `Forecaster` flattens `history` into per-road features, so time exists only
    in the weight layout and the model cannot share what it learns about a trend
    across offsets. This keeps the time axis.
    """

    def __init__(
        self,
        data: Windows,
        hidden: int = 64,
        layers: int = 2,
        conv: type[nn.Module] = GCNConv,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = nn.Linear(data.num_features + 1, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.layers = nn.ModuleList(conv(hidden, hidden) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, data.horizon)

    def forward(self, x: Tensor, x_mask: Tensor, edge_index: Tensor) -> Tensor:
        batch, history, roads, _ = x.shape
        features = torch.cat([x, x_mask.unsqueeze(-1).to(x.dtype)], dim=-1)
        # The GRU wants [sequences, time, channels], so roads fold into the batch
        # and every road shares one recurrent cell, as the conv layers share weights.
        flat = features.permute(0, 2, 1, 3).reshape(batch * roads, history, -1)
        h = torch.relu(self.encoder(flat))
        h = self.gru(h)[0][:, -1].reshape(batch, roads, -1)
        for layer in self.layers:
            h = h + self.dropout(torch.relu(layer(h, edge_index)))
        return self.head(h).permute(0, 2, 1)


class TreatmentAware(Forecaster):
    """`Forecaster`'s trunk with one outcome head per exposure state.

    The trunk sees only pre-treatment inputs, so exposure enters at the head
    alone. Training supervises the factual state only; the others are
    predictions, and a difference between two of them is a model contrast, not
    an identified causal effect.
    """

    def __init__(
        self,
        data: Windows,
        hidden: int = 64,
        layers: int = 2,
        conv: type[nn.Module] = GCNConv,
        dropout: float = 0.1,
    ):
        super().__init__(data, hidden, layers, conv, dropout)
        self.head = nn.Linear(hidden, len(EXPOSURES) * data.horizon)

    def outcomes(self, x: Tensor, x_mask: Tensor, edge_index: Tensor) -> Tensor:
        """`[batch, exposures, horizon, roads]`."""
        h = self.trunk(x, x_mask, edge_index)
        batch, roads, _ = h.shape
        out = self.head(h).reshape(batch, roads, len(EXPOSURES), -1)
        return out.permute(0, 2, 3, 1)

    def forward(self, x: Tensor, x_mask: Tensor, edge_index: Tensor, exposure: Tensor) -> Tensor:
        return self.outcomes(x, x_mask, edge_index).gather(1, exposure.unsqueeze(1)).squeeze(1)


BASELINES = {"persistence": Persistence, "historical_mean": HistoricalMean}
CONVS = {"mlp": _NoGraph, "gcn": GCNConv, "sage": SAGEConv}
TEMPORAL = {"tgru": _NoGraph, "stgcn": GCNConv}
TREATMENT = {"treatment_mlp": _NoGraph, "treatment_gcn": GCNConv}
#: The seven forecasters of the paper's comparison table.
MODELS = (*BASELINES, *CONVS, *TEMPORAL)
ALL_MODELS = (*MODELS, *TREATMENT)


def build_model(name: str, data: Windows, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
    if name in BASELINES:
        return BASELINES[name](data)
    if name in CONVS:
        return Forecaster(data, hidden, layers, CONVS[name], dropout)
    if name in TEMPORAL:
        return SpatioTemporal(data, hidden, layers, TEMPORAL[name], dropout)
    if name in TREATMENT:
        return TreatmentAware(data, hidden, layers, TREATMENT[name], dropout)
    raise ValueError(f"unknown model {name!r}; choose from {ALL_MODELS}")


def predict(model, batch: dict[str, Tensor], edge_index: Tensor) -> Tensor:
    if isinstance(model, TreatmentAware):
        return model(batch["x"], batch["x_mask"], edge_index, batch["exposure"])
    if isinstance(model, nn.Module):
        return model(batch["x"], batch["x_mask"], edge_index)
    return model.predict(batch)


def fit(
    model,
    sets: dict[str, Windows],
    edge_index: Tensor,
    loss_name: str = "mae",
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    patience: int = 4,
    device: str = "cpu",
    verbose: bool = True,
) -> list[dict]:
    """Train a forecaster, or fit a baseline, on the training split.

    The loss is masked, so a missing or crash-contaminated target contributes
    nothing to the gradient instead of pulling the prediction towards zero.
    Early stopping on validation MAE; the best epoch's weights are restored.
    """
    if not isinstance(model, torch.nn.Module):
        model.fit(sets["train"])
        return []

    where = resolve_device(device)
    model.to(where)
    edge_index = edge_index.to(where)
    power = LOSSES[loss_name]
    scale = sets["train"].std ** (2 if loss_name == "mse" else 1)
    loader = DataLoader(sets["train"], batch_size=batch_size, shuffle=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_epoch, state, history = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            batch = on_device(batch, where)
            loss = masked_loss(
                predict(model, batch, edge_index), batch["y"], batch["y_mask"], power
            )
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            losses.append(float(loss.detach()))
        val = evaluate(model, sets["val"], edge_index, batch_size, device)
        history.append(
            {"epoch": epoch, f"train_{loss_name}": round(float(np.mean(losses)) * scale, 4)}
            | {f"val_{k}": v for k, v in val.items()}
        )
        if verbose:
            print(f"epoch {epoch:3d}  val MAE {val['mae']:6.3f} mph", flush=True)
        if val["mae"] < best - 1e-5:
            best, best_epoch = val["mae"], epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            if verbose:
                print(f"early stop at epoch {epoch}; best was epoch {best_epoch}")
            break
    if state is not None:
        model.load_state_dict(state)
    return history


@torch.no_grad()
def evaluate(
    model, data: Windows, edge_index: Tensor, batch_size: int = 64, device: str = "cpu"
) -> dict:
    """Forecast MAE and RMSE in mph over observed, crash-free targets.

    Errors accumulate in running float64 sums on the CPU, so a year of roads
    never has to fit in memory and MPS's lack of float64 cannot bite.
    """
    where = resolve_device(device) if isinstance(model, torch.nn.Module) else torch.device("cpu")
    if isinstance(model, torch.nn.Module):
        model.eval().to(where)
    edge_index = edge_index.to(where)
    absolute, square, count = (torch.zeros(data.horizon, dtype=torch.float64) for _ in range(3))
    for batch in DataLoader(data, batch_size=batch_size):
        batch = on_device(batch, where)
        out = predict(model, batch, edge_index)
        error = (masked_error(out, batch["y"], batch["y_mask"]) * data.std).cpu().double()
        absolute += error.abs().sum(dim=(0, 2))
        square += error.pow(2).sum(dim=(0, 2))
        count += batch["y_mask"].cpu().sum(dim=(0, 2))
    total = count.sum()
    if not total:
        raise ValueError("no observed crash-free targets to evaluate on")
    per_step = (absolute / count.clamp(min=1)).tolist()
    return {
        "mae": float(absolute.sum() / total),
        "rmse": float((square.sum() / total).sqrt()),
        # None, not 0.0, for a horizon step with no targets: not the same thing.
        "mae_by_minutes": {
            str((step + 1) * BIN_MINUTES): round(value, 3) if count[step] else None
            for step, value in enumerate(per_step)
        },
        "n_targets": int(total),
    }


@torch.no_grad()
def effects(
    model, data: Windows, edge_index: Tensor, batch_size: int = 64, device: str = "cpu"
) -> pd.DataFrame:
    """Observed minus predicted no-accident speed, per window, road and step.

    Negative means slower than the counterfactual. One row per unmasked target,
    in mph. Forecast accuracy alone does not make this causal.
    """
    where = resolve_device(device) if isinstance(model, torch.nn.Module) else torch.device("cpu")
    if isinstance(model, torch.nn.Module):
        model.eval().to(where)
    edge_index = edge_index.to(where)
    frames = []
    for batch in DataLoader(data, batch_size=batch_size):
        batch = on_device(batch, where)
        prediction = predict(model, batch, edge_index).cpu()
        batch = {k: v.cpu() if hasattr(v, "cpu") else v for k, v in batch.items()}
        mask = batch["y_mask"]
        at = mask.nonzero()
        frames.append(
            pd.DataFrame(
                {
                    "origin": batch["origin"][at[:, 0]].numpy(),
                    "minutes": (at[:, 1].numpy() + 1) * BIN_MINUTES,
                    "road": at[:, 2].numpy(),
                    "observed": (batch["y"] * data.std + data.mean)[mask].numpy(),
                    "predicted": (prediction * data.std + data.mean)[mask].numpy(),
                    "effect": ((batch["y"] - prediction) * data.std)[mask].numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@torch.no_grad()
def exposure_effects(
    model, data: Windows, edge_index: Tensor, batch_size: int = 64, device: str = "cpu"
) -> pd.DataFrame:
    """Each cell's outcome under its factual exposure and under `none`, in mph.

    `effect` is the difference between two of the model's own heads. Factual
    supervision does not identify it: nothing in the data says what an exposed
    road would have done unexposed. Read it as a model contrast, never as a
    measured effect.
    """
    where = resolve_device(device)
    model.eval().to(where)
    edge_index = edge_index.to(where)
    frames = []
    for batch in DataLoader(data, batch_size=batch_size):
        batch = on_device(batch, where)
        outcomes = model.outcomes(batch["x"], batch["x_mask"], edge_index).cpu()
        batch = {k: v.cpu() if hasattr(v, "cpu") else v for k, v in batch.items()}
        exposure = batch["exposure"]
        factual = outcomes.gather(1, exposure.unsqueeze(1)).squeeze(1)
        untreated = outcomes[:, EXPOSURES.index("none")]
        mask = batch["y_mask"]
        at = mask.nonzero()
        frames.append(
            pd.DataFrame(
                {
                    "origin": batch["origin"][at[:, 0]].numpy(),
                    "minutes": (at[:, 1].numpy() + 1) * BIN_MINUTES,
                    "road": at[:, 2].numpy(),
                    "exposure": exposure[mask].numpy(),
                    "effect": ((factual - untreated) * data.std)[mask].numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
