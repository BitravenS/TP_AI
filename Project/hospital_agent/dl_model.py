"""Block 3b — Deep Learning: a GRU reads the last 5 vital-sign readings and predicts the *trajectory-aware* risk."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .data_gen import LEVELS, SEQ_CHANNELS, SEQ_LEN, last_step_frame, make_sequence_dataset
from .ml_model import MODEL_DIR, SEED, candidate_models, metrics

torch.set_num_threads(2)


class GRUClassifier(nn.Module):
    def __init__(self, n_ch: int = len(SEQ_CHANNELS), hidden: int = 48):
        super().__init__()
        self.gru = nn.GRU(n_ch, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 4))

    def forward(self, x, age):
        _, h = self.gru(x)                       # h: (1, B, hidden) = summary of the whole sequence
        return self.head(torch.cat([h[-1], age[:, None]], dim=1))


class RiskDL:
    """A trained GRU plus the normalisation statistics it was trained with."""
    MIN_READINGS = SEQ_LEN

    def __init__(self, model: GRUClassifier, mu, sd, amu: float, asd: float):
        self.model, self.mu, self.sd, self.amu, self.asd = model.eval(), mu, sd, amu, asd

    @classmethod
    def load(cls) -> "RiskDL":
        path = MODEL_DIR / "risk_gru.pt"
        if not path.exists():
            return train()[0]
        ck = torch.load(path, weights_only=False)
        model = GRUClassifier()
        model.load_state_dict(ck["state"])
        return cls(model, ck["mu"], ck["sd"], ck["amu"], ck["asd"])

    def save(self) -> None:
        MODEL_DIR.mkdir(exist_ok=True)
        torch.save(dict(state=self.model.state_dict(), mu=self.mu, sd=self.sd, amu=self.amu, asd=self.asd), MODEL_DIR / "risk_gru.pt")

    def predict(self, p) -> Optional[Tuple[str, float, List[float]]]:
        """Risk from the most recent 5 readings of a patient, or None if fewer are available."""
        rows = p.readings()
        if len(rows) < self.MIN_READINGS:
            return None
        seq = np.array([[r[c] for c in SEQ_CHANNELS] for r in rows[-SEQ_LEN:]], dtype="float32")
        x = torch.tensor((seq - self.mu) / self.sd, dtype=torch.float32)[None]
        a = torch.tensor([(p.age - self.amu) / self.asd], dtype=torch.float32)
        with torch.no_grad():
            proba = torch.softmax(self.model(x, a), 1)[0].numpy()
        i = int(proba.argmax())
        return LEVELS[i], float(proba[i]), proba.tolist()


def train(n: int = 8000, epochs: int = 40) -> Tuple[RiskDL, Dict]:
    """Train the GRU (70/10/20 split, class-weighted loss, early stopping) and compare it with tabular random forests."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    X, age, y = make_sequence_dataset(n=n, seed=1)
    idx = np.arange(n)
    np.random.default_rng(SEED).shuffle(idx)
    cut_tr, cut_va = int(0.7 * n), int(0.8 * n)
    tr, va, te = idx[:cut_tr], idx[cut_tr:cut_va], idx[cut_va:]
    mu, sd = X[tr].reshape(-1, X.shape[-1]).mean(0), X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
    amu, asd = float(age[tr].mean()), float(age[tr].std())
    prep = lambda ix: (torch.tensor((X[ix] - mu) / sd, dtype=torch.float32), torch.tensor((age[ix] - amu) / asd, dtype=torch.float32),
                       torch.tensor(y[ix], dtype=torch.long))
    (xtr, atr, ytr), (xva, ava, yva), (xte, ate, _) = prep(tr), prep(va), prep(te)

    model = GRUClassifier()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(len(ytr) / (4 * np.bincount(y[tr], minlength=4)), dtype=torch.float32))
    best_val, best_epoch, best_state, hist = 1e9, 0, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            lossf(model(xtr[b], atr[b]), ytr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl, tl = float(lossf(model(xva, ava), yva)), float(lossf(model(xtr, atr), ytr))
        hist.append(dict(epoch=ep + 1, train_loss=tl, val_loss=vl))
        if vl < best_val:
            best_val, best_epoch, best_state = vl, ep + 1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)       # early stopping: keep the best-validation epoch
    model.eval()
    with torch.no_grad():
        pred = model(xte, ate).argmax(1).numpy()

    # baselines on the same test patients: does the temporal view bring anything?
    views = {"RandomForest on LAST reading only (classical ML view)": last_step_frame(X, age).values,
             "RandomForest on flattened 5 readings": np.concatenate([X.reshape(n, -1), age[:, None]], axis=1)}
    baselines = {}
    for label, feats in views.items():
        rf = candidate_models()["RandomForest"].fit(feats[tr], y[tr])
        baselines[label] = metrics(y[te], rf.predict(feats[te]))
    report = dict(dataset=dict(n=n, seq_len=SEQ_LEN, channels=SEQ_CHANNELS, class_distribution={LEVELS[i]: int((y == i).sum()) for i in range(4)},
                               train=len(tr), val=len(va), test=len(te)),
                  gru=metrics(y[te], pred), best_epoch=best_epoch, baselines=baselines, history=hist,
                  parameters=int(sum(p.numel() for p in model.parameters())))
    return RiskDL(model, mu, sd, amu, asd), report
