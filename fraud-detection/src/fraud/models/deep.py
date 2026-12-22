"""Neural candidates: an MLP on single transactions and a GRU on the customer's recent transactions.

PyTorch is a training-only dependency; the API image does not contain it, so nothing used for serving
may import this module. Results on a GPU (MPS/CUDA) are not bit-reproducible between runs.
"""

from __future__ import annotations

import gc
import logging
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from fraud.constants import CATEGORICAL_FEATURES
from fraud.models.classical import ModelTable
from fraud.models.preprocess import NumericBlock

log = logging.getLogger("fraud.train")

if sys.platform == "darwin":
    # The macOS wheels of PyTorch and LightGBM load two OpenMP runtimes; multi-threaded CPU operators of
    # PyTorch then hang or crash. One CPU thread avoids it (training itself runs on the GPU).
    torch.set_num_threads(1)

MIN_CATEGORY_COUNT = 5
MISSING = -9.99e8


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CategoryIndex:
    """Embedding index per category; missing is a value of its own, rare and unseen values share index 0."""

    def fit(self, X: pd.DataFrame) -> CategoryIndex:
        self.vocab_ = {}
        for c in X.columns:
            counts = X[c].fillna(MISSING).value_counts()
            keep = counts.index[counts >= MIN_CATEGORY_COUNT]
            self.vocab_[c] = pd.Series(np.arange(1, len(keep) + 1), index=keep)
        self.sizes_ = [len(v) + 1 for v in self.vocab_.values()]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.stack([X[c].fillna(MISSING).map(v).fillna(0).to_numpy("int64") for c, v in self.vocab_.items()],
                        axis=1)


class Embeddings(nn.Module):
    def __init__(self, sizes: list[int]):
        super().__init__()
        self.dims = [min(16, max(2, round(1.6 * n**0.56))) for n in sizes]
        self.tables = nn.ModuleList([nn.Embedding(n, d) for n, d in zip(sizes, self.dims, strict=True)])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.05)

    def forward(self, codes):
        return [table(codes[..., i]) for i, table in enumerate(self.tables)]


class MLPNet(nn.Module):
    def __init__(self, n_numeric: int, sizes: list[int], hidden_layers: list[int], dropout: float):
        super().__init__()
        self.embeddings = Embeddings(sizes)
        layers, width = [], n_numeric + sum(self.embeddings.dims)
        for h in hidden_layers:
            layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.layers = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, numeric, codes):
        return self.layers(torch.cat([numeric, *self.embeddings(codes)], dim=1)).squeeze(1)


class GRUNet(nn.Module):
    def __init__(self, n_numeric: int, sizes: list[int], hidden: int):
        super().__init__()
        self.embeddings = Embeddings(sizes)
        self.project = nn.Sequential(nn.Linear(n_numeric + sum(self.embeddings.dims), hidden), nn.ReLU())
        self.cell = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.hidden = hidden

    def forward(self, numeric, codes, mask):
        """numeric B x K x d, codes B x K x c, mask B x K (1 = real transaction, 0 = left padding)."""
        x = self.project(torch.cat([numeric, *self.embeddings(codes)], dim=-1))
        h = x.new_zeros(x.shape[0], self.hidden)
        for t in range(x.shape[1]):
            real = mask[:, t:t + 1]
            h = real * self.cell(x[:, t], h) + (1 - real) * h  # padding keeps the state
        return self.head(h).squeeze(1)


def recent_transactions(uid: np.ndarray, dt: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of the last `length` transactions of the same uid, oldest first, ending with the row
    itself (-1 = padding), and the hours since the previous one. Rows without uid have no history."""
    n = len(uid)
    codes = pd.factorize(uid)[0].astype("int64")
    unknown = codes < 0
    codes[unknown] = codes.max(initial=-1) + 1 + np.arange(unknown.sum())
    order = np.lexsort((np.arange(n), dt, codes))
    groups = pd.DataFrame({"g": codes[order], "pos": order, "dt": dt[order].astype("float64")}).groupby("g", sort=False)
    context = np.full((n, length), -1, dtype="int64")
    for back in range(length):
        context[order, length - 1 - back] = groups["pos"].shift(back).fillna(-1).to_numpy("int64")
    gap_hours = np.empty(n)
    gap_hours[order] = groups["dt"].diff().to_numpy() / 3600
    return context, gap_hours


class _DeepCandidate:
    explainable = False

    def __init__(self, params: dict, training: dict, seed: int):
        self.params = dict(params)
        self.training = dict(training)
        self.seed = seed
        self.info: dict = {}

    # Subclasses: _prepare(table) learns extra state, _network() builds the module,
    # _batcher(X, table) returns a function mapping row positions to the network inputs.
    def fit_score(self, table: ModelTable) -> dict[str, np.ndarray]:
        device = pick_device(self.training["device"])
        train_X = table.features("train")
        self.categorical_ = [c for c in table.X.columns if c in set(CATEGORICAL_FEATURES)]
        self.numeric_ = [c for c in table.X.columns if c not in set(CATEGORICAL_FEATURES)]
        self.block_ = NumericBlock().fit(train_X[self.numeric_])
        self.index_ = CategoryIndex().fit(train_X[self.categorical_])
        self._prepare(table)
        batch = self._batcher(table.X, device, table)
        positions = {s: torch.arange(sl.start, sl.stop, device=device) for s, sl in table.splits.items()}
        self._train(batch, positions, table, device)
        scores = {s: self._predict(batch, positions[s]) for s in ("val", "test")}
        self.net_.cpu()
        del batch, positions
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        return scores

    def _train(self, batch, positions: dict, table: ModelTable, device: torch.device) -> None:
        cfg = self.training
        torch.manual_seed(self.seed)
        self.net_ = self._network().to(device)
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=cfg["learning_rate"],
                                      weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        loss_fn = nn.BCEWithLogitsLoss()
        shuffler = torch.Generator().manual_seed(self.seed)
        rows, y_val = positions["train"], table.target("val")
        y = torch.from_numpy(table.target("train").astype("float32")).to(device)
        best, best_epoch, best_state, size = -1.0, 0, None, cfg["batch_size"]
        for epoch in range(1, cfg["max_epochs"] + 1):
            self.net_.train()
            order = torch.randperm(len(rows), generator=shuffler).to(device)
            for i in range(0, len(rows), size):
                idx = order[i:i + size]
                if len(idx) < 2:  # batch normalisation needs two rows
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss_fn(self.net_(*batch(rows[idx])), y[idx]).backward()
                optimizer.step()
            score = average_precision_score(y_val, self._predict(batch, positions["val"]))
            scheduler.step(score)
            log.info("%s epoch %d: val PR-AUC %.4f", type(self).__name__, epoch, score)
            if score > best:
                best, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            elif epoch - best_epoch >= cfg["patience"]:
                break
        self.net_.load_state_dict(best_state)
        self.info = {"device": device.type, "best_epoch": best_epoch, "epochs": epoch,
                     "parameters": sum(p.numel() for p in self.net_.parameters())}

    @torch.no_grad()
    def _predict(self, batch, rows: torch.Tensor, size: int = 8192) -> np.ndarray:
        self.net_.eval()
        parts = [torch.sigmoid(self.net_(*batch(rows[i:i + size]))).float().cpu() for i in range(0, len(rows), size)]
        return torch.cat(parts).numpy().astype("float64")

    def _tensors(self, X: pd.DataFrame, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.from_numpy(self.block_.transform(X[self.numeric_])).to(device),
                torch.from_numpy(self.index_.transform(X[self.categorical_])).to(device))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """CPU inference on independent rows."""
        cpu = torch.device("cpu")
        return self._predict(self._batcher(X, cpu, None), torch.arange(len(X)))


class MLPModel(_DeepCandidate):
    def _prepare(self, table: ModelTable) -> None:
        pass

    def _network(self) -> nn.Module:
        return MLPNet(self.block_.n_outputs, self.index_.sizes_, **self.params)

    def _batcher(self, X: pd.DataFrame, device: torch.device, table: ModelTable | None):
        numeric, codes = self._tensors(X, device)
        return lambda rows: (numeric[rows], codes[rows])


class GRUModel(_DeepCandidate):
    """Each step = the MLP representation of one transaction plus the time since the previous one.
    Without a table (predict_proba) every row is scored as a customer with no history."""

    def _prepare(self, table: ModelTable) -> None:
        self.context_, gap = recent_transactions(table.uid, table.dt, self.params["sequence_length"])
        self.gap_ = np.log1p(gap)
        train = self.gap_[table.splits["train"]]
        self.gap_median_ = float(np.nanmedian(train)) if not np.isnan(train).all() else 0.0
        filled = np.where(np.isnan(train), self.gap_median_, train)
        self.gap_mean_, self.gap_std_ = float(filled.mean()), float(filled.std()) or 1.0

    def _network(self) -> nn.Module:
        return GRUNet(self.block_.n_outputs + 2, self.index_.sizes_, self.params["hidden"])

    def _batcher(self, X: pd.DataFrame, device: torch.device, table: ModelTable | None):
        if table is None:
            context, gap = np.arange(len(X))[:, None], np.full(len(X), np.nan)
        else:
            context, gap = self.context_, self.gap_
            del self.context_, self.gap_  # training-only state, not part of the fitted model
        numeric, codes = self._tensors(X, device)
        filled = (np.where(np.isnan(gap), self.gap_median_, gap) - self.gap_mean_) / self.gap_std_
        gap_t = torch.from_numpy(np.column_stack([filled, np.isnan(gap)]).astype("float32")).to(device)
        context_t = torch.from_numpy(context).to(device)

        def batch(rows):
            steps = context_t[rows]
            real = steps >= 0
            steps, mask = steps.clamp(min=0), real.unsqueeze(-1)
            return torch.cat([numeric[steps], gap_t[steps]], dim=-1) * mask, codes[steps] * mask, real.float()

        return batch
