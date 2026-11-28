"""Forecasters, training loop, metrics, per-cell residuals. `mlp`/`gcn` and `tgru`/`stgcn`
differ only in edges, so those pairs isolate the graph."""

import itertools
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch_geometric.nn import GCNConv, SAGEConv

from traffic_spillovers.data import BIN_MINUTES
from traffic_spillovers.events import EXPOSURES, WEEK_SLOTS

# Frozen capacity and optimiser, never varied across arms.
HIDDEN, LAYERS, DROPOUT, LR, WEIGHT_DECAY, BATCH = 64, 2, 0.1, 1e-3, 1e-4, 64
CAPACITY = dict(
    hidden=HIDDEN,
    layers=LAYERS,
    dropout=DROPOUT,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    batch_size=BATCH,
)


def on_device(batch, device):
    return {k: v.to(device) if k != "origin" else v for k, v in batch.items()}


def masked_error(pred, y, mask):
    # selected, not multiplied: a NaN at a masked-out cell must not poison the sum
    return torch.where(mask, pred - y, torch.zeros((), dtype=pred.dtype))


def masked_loss(pred, y, mask):
    count = mask.sum()
    return masked_error(pred, y, mask).abs().sum() / count if count else (pred * 0).sum()


def balanced_loss(pred, y, mask, exposure):
    """Each exposure state present in the batch weighs the same, however rare its cells."""
    error = masked_error(pred, y, mask).abs()
    states = [mask & (exposure == state) for state in range(len(EXPOSURES))]
    return torch.stack([error[cells].mean() for cells in states if cells.any()]).mean()


def last_observed(x, x_mask):
    newest = x_mask.shape[1] - 1 - torch.flip(x_mask, [1]).float().argmax(dim=1)
    value = x[..., 0].gather(1, newest.unsqueeze(1)).squeeze(1)
    return torch.where(x_mask.any(dim=1), value, torch.zeros_like(value))


class Persistence:
    def __init__(self, data):
        self.horizon = data.horizon

    def fit(self, data):
        return self

    @torch.no_grad()
    def predict(self, batch):
        return last_observed(batch["x"], batch["x_mask"]).unsqueeze(1).expand(-1, self.horizon, -1)


class HistoricalMean:
    def __init__(self, data):
        self.horizon, self.slot = data.horizon, data.slot

    def fit(self, data):
        values = data.values.numpy()
        bins = np.unique((data.origins.numpy()[:, None] + np.arange(1, self.horizon + 1)).ravel())
        seen = np.isfinite(values[bins]) & data.clean.numpy()[bins]
        filled = np.where(seen, values[bins], 0.0)
        slots = data.slot.numpy()[bins]
        total = np.zeros((WEEK_SLOTS, values.shape[1]))
        count = np.zeros_like(total)
        np.add.at(total, slots, filled)
        np.add.at(count, slots, seen)
        overall = filled.sum() / max(seen.sum(), 1)
        table = np.divide(total, count, out=np.full_like(total, overall), where=count > 0)
        self.table = torch.from_numpy(data.encode(table).astype("float32"))
        return self

    @torch.no_grad()
    def predict(self, batch):
        bins = batch["origin"].unsqueeze(1) + torch.arange(1, self.horizon + 1).unsqueeze(0)
        return self.table[self.slot[bins]]


class _NoGraph(nn.Linear):
    def forward(self, x, edge_index=None):
        return super().forward(x)


class Forecaster(nn.Module):
    def __init__(self, data, conv):
        super().__init__()
        self.encoder = nn.Linear(data.history * (data.num_features + 1), HIDDEN)
        self.layers = nn.ModuleList(conv(HIDDEN, HIDDEN) for _ in range(LAYERS))
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN, data.horizon)

    def trunk(self, x, x_mask, edge_index):
        batch, _, roads, _ = x.shape
        features = torch.cat([x, x_mask.unsqueeze(-1).to(x.dtype)], dim=-1)
        h = torch.relu(self.encoder(features.permute(0, 2, 1, 3).reshape(batch, roads, -1)))
        for layer in self.layers:
            h = h + self.dropout(torch.relu(layer(h, edge_index)))
        return h

    def forward(self, x, x_mask, edge_index):
        return self.head(self.trunk(x, x_mask, edge_index)).permute(0, 2, 1)


class SpatioTemporal(nn.Module):
    def __init__(self, data, conv):
        super().__init__()
        self.encoder = nn.Linear(data.num_features + 1, HIDDEN)
        self.gru = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.layers = nn.ModuleList(conv(HIDDEN, HIDDEN) for _ in range(LAYERS))
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN, data.horizon)

    def forward(self, x, x_mask, edge_index):
        batch, history, roads, _ = x.shape
        features = torch.cat([x, x_mask.unsqueeze(-1).to(x.dtype)], dim=-1)
        h = torch.relu(
            self.encoder(features.permute(0, 2, 1, 3).reshape(batch * roads, history, -1))
        )
        h = self.gru(h)[0][:, -1].reshape(batch, roads, -1)
        for layer in self.layers:
            h = h + self.dropout(torch.relu(layer(h, edge_index)))
        return self.head(h).permute(0, 2, 1)


class TreatmentAware(Forecaster):
    """One head per exposure state; only the factual head is supervised, so a difference
    between heads is a model contrast, not an effect."""

    def __init__(self, data, conv):
        super().__init__(data, conv)
        self.head = nn.Linear(HIDDEN, len(EXPOSURES) * data.horizon)

    def outcomes(self, x, x_mask, edge_index):
        h = self.trunk(x, x_mask, edge_index)
        return self.head(h).reshape(h.shape[0], h.shape[1], len(EXPOSURES), -1).permute(0, 2, 3, 1)

    def forward(self, x, x_mask, edge_index, exposure):
        return self.outcomes(x, x_mask, edge_index).gather(1, exposure.unsqueeze(1)).squeeze(1)


BASELINES = {"persistence": Persistence, "historical_mean": HistoricalMean}
CONVS = {"mlp": _NoGraph, "gcn": GCNConv, "sage": SAGEConv}
TEMPORAL = {"tgru": _NoGraph, "stgcn": GCNConv}
TREATMENT = {"treatment_mlp": _NoGraph, "treatment_gcn": GCNConv}
MODELS = (*BASELINES, *CONVS, *TEMPORAL)  # the seven of the forecast table


def build_model(name, data):
    if name in BASELINES:
        return BASELINES[name](data)
    if name in CONVS:
        return Forecaster(data, CONVS[name])
    if name in TEMPORAL:
        return SpatioTemporal(data, TEMPORAL[name])
    return TreatmentAware(data, TREATMENT[name])


def predict(model, batch, edge_index):
    if isinstance(model, TreatmentAware):
        return model(batch["x"], batch["x_mask"], edge_index, batch["exposure"])
    if isinstance(model, nn.Module):
        return model(batch["x"], batch["x_mask"], edge_index)
    return model.predict(batch)


def fit(model, sets, edge_index, epochs, patience, device, balance_exposure=False, steps=None):
    """The model at its best validation epoch, and what training it took. An epoch is one
    shuffled pass and training stops after `patience` epochs without improvement. With
    `steps`, an epoch is instead exactly that many minibatches drawn by cycling the
    shuffled windows, reshuffled every pass, and none is skipped: two training sets of
    any size then get the same number of optimiser updates."""
    record = {"epochs": 0, "updates": 0, "examples": 0}
    if not isinstance(model, nn.Module):
        return model.fit(sets["train"]), record
    where = torch.device(device)
    model.to(where)
    edge_index = edge_index.to(where)
    loader = DataLoader(sets["train"], batch_size=BATCH, shuffle=True)
    cycled = itertools.chain.from_iterable(itertools.repeat(loader))
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best, best_epoch, state = float("inf"), 0, None
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in itertools.islice(cycled, steps) if steps else loader:
            record["updates"] += 1
            record["examples"] += len(batch["origin"])
            batch = on_device(batch, where)
            scored = (predict(model, batch, edge_index), batch["y"], batch["y_mask"])
            if balance_exposure:
                loss = balanced_loss(*scored, batch["exposure"])
            else:
                loss = masked_loss(*scored)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
        val = evaluate(model, sets["val"], edge_index, device)["mae"]
        record["epochs"] = epoch
        spent = f"{record['updates']:,} updates, {time.time() - started:.0f} s"
        print(f"  epoch {epoch:3d}  val MAE {val:6.3f} mph  {spent}", flush=True)
        if val < best - 1e-5:
            best, best_epoch = val, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif not steps and epoch - best_epoch >= patience:
            break
    if where.type == "cuda":
        print(f"  peak GPU memory {torch.cuda.max_memory_allocated(where) / 2**30:.2f} GiB")
    model.load_state_dict(state)
    return model, record


def _loop(model, data, edge_index, device):
    where = torch.device(device if isinstance(model, nn.Module) else "cpu")
    if isinstance(model, nn.Module):
        model.eval().to(where)
    edge_index = edge_index.to(where)
    for batch in DataLoader(data, batch_size=BATCH):
        yield on_device(batch, where), edge_index


@torch.no_grad()
def evaluate(model, data, edge_index, device):
    absolute, square, count = (torch.zeros(data.horizon, dtype=torch.float64) for _ in range(3))
    for batch, edges in _loop(model, data, edge_index, device):
        error = (
            (masked_error(predict(model, batch, edges), batch["y"], batch["y_mask"]) * data.std)
            .cpu()
            .double()
        )
        absolute += error.abs().sum(dim=(0, 2))
        square += error.pow(2).sum(dim=(0, 2))
        count += batch["y_mask"].cpu().sum(dim=(0, 2))
    total = count.sum()
    return {
        "mae": float(absolute.sum() / total),
        "rmse": float((square.sum() / total).sqrt()),
        "mae_by_minutes": {
            str((step + 1) * BIN_MINUTES): round(float(absolute[step] / count[step]), 3)
            if count[step]
            else None
            for step in range(data.horizon)
        },
        "n_targets": int(total),
    }


def _cells(batch, mask, columns):
    at = mask.nonzero()
    frame = {
        "origin": batch["origin"][at[:, 0]].numpy(),
        "minutes": (at[:, 1].numpy() + 1) * BIN_MINUTES,
        "road": at[:, 2].numpy(),
    }
    return pd.DataFrame(frame | {name: value[mask].numpy() for name, value in columns.items()})


@torch.no_grad()
def effects(model, data, edge_index, device):
    frames = []
    for batch, edges in _loop(model, data, edge_index, device):
        prediction = predict(model, batch, edges).cpu()
        batch = {k: v.cpu() for k, v in batch.items()}
        frames.append(
            _cells(
                batch,
                batch["y_mask"],
                {
                    "observed": batch["y"] * data.std + data.mean,
                    "predicted": prediction * data.std + data.mean,
                    "effect": (batch["y"] - prediction) * data.std,
                },
            )
        )
    return pd.concat(frames, ignore_index=True)


@torch.no_grad()
def exposure_effects(model, data, edge_index, device):
    frames = []
    for batch, edges in _loop(model, data, edge_index, device):
        outcomes = model.outcomes(batch["x"], batch["x_mask"], edges).cpu()
        batch = {k: v.cpu() for k, v in batch.items()}
        factual = outcomes.gather(1, batch["exposure"].unsqueeze(1)).squeeze(1)
        contrast = (factual - outcomes[:, EXPOSURES.index("none")]) * data.std
        frames.append(
            _cells(batch, batch["y_mask"], {"exposure": batch["exposure"], "effect": contrast})
        )
    return pd.concat(frames, ignore_index=True)
