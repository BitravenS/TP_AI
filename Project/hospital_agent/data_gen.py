"""Synthetic patient datasets for Block 3.

No public dataset with all the required fields (vitals + symptoms + 4-level risk + short vital-sign
time series) can be redistributed with this project, so both datasets are SIMULATED.  Labels come from
a documented NEWS2-inspired early-warning score plus noise (``label_noise``) that stands for unobserved
clinical factors.  The models therefore learn a *simulated* risk function: this is a decision-support
prototype, not a clinically validated predictor (see REPORT.md, limitations).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

LEVELS = ["Low", "Medium", "High", "Critical"]
SYMPTOM_COLS = ["chest_pain", "shortness_of_breath", "abdominal_pain", "headache", "altered_consciousness"]
STATIC_FEATURES = ["age", "hr", "sbp", "spo2", "temp", "rr"] + SYMPTOM_COLS
SEQ_CHANNELS = ["hr", "sbp", "spo2", "rr", "temp"]
SEQ_LEN = 5
CUTS = (5.0, 9.0, 14.0)    # score thresholds: <5 Low, <9 Medium, <14 High, else Critical
SEQ_BONUS = 1.5            # weight of the deterioration trend in the temporal label


def _bins(x, edges, pts):
    """Piecewise-constant score: pts[i] for edges[i-1] <= x < edges[i]."""
    return np.select([x < e for e in edges], pts[:-1], default=pts[-1])


def vital_score(age, hr, sbp, spo2, temp, rr):
    """NEWS2-inspired early-warning sub-scores (vectorised)."""
    s = _bins(hr, [41, 51, 91, 111, 131], [3, 1, 0, 1, 2, 3])
    s = s + _bins(sbp, [91, 101, 111, 220], [3, 2, 1, 0, 3])
    s = s + _bins(spo2, [92, 94, 96], [3, 2, 1, 0])
    s = s + _bins(temp, [35.1, 36.1, 38.1, 39.1], [3, 1, 0, 1, 2])
    s = s + _bins(rr, [9, 12, 21, 25], [3, 1, 0, 2, 3])
    return s + np.where(age >= 65, 0.5, 0) + np.where(age >= 80, 0.5, 0)


def symptom_score(age, cp, sob, ab, ha, ac):
    return 1.5 * cp + 0.5 * cp * (age >= 60) + 1.0 * sob + 0.5 * ab + 0.2 * ha + 3.0 * ac


def to_level(score) -> np.ndarray:
    return np.digitize(score, CUTS)  # 0..3


def static_score(df: pd.DataFrame) -> np.ndarray:
    return vital_score(df.age.values, df.hr.values, df.sbp.values, df.spo2.values, df.temp.values, df.rr.values) + \
        symptom_score(df.age.values, df.chest_pain.values, df.shortness_of_breath.values, df.abdominal_pain.values,
                      df.headache.values, df.altered_consciousness.values)


def _condition_draw(rng: np.random.Generator, n: int) -> Dict[str, np.ndarray]:
    """Draw vitals from a mixture of patient conditions (stable / unwell / seriously ill)."""
    cond = rng.choice(3, size=n, p=[0.45, 0.33, 0.22])
    age = np.clip(rng.normal([45, 58, 68][0], 18, n) * (cond == 0) + rng.normal(58, 18, n) * (cond == 1)
                  + rng.normal(68, 15, n) * (cond == 2), 18, 98).round()
    hr = rng.normal(np.choose(cond, [78, 98, 118]), np.choose(cond, [10, 14, 18]))
    sbp = rng.normal(np.choose(cond, [122, 112, 96]), np.choose(cond, [12, 16, 18]))
    spo2 = np.minimum(100, rng.normal(np.choose(cond, [97.5, 94.5, 90.5]), np.choose(cond, [1.3, 2.4, 3.5])))
    temp = rng.normal(np.choose(cond, [36.8, 37.7, 38.4]), np.choose(cond, [0.35, 0.7, 0.9]))
    rr = rng.normal(np.choose(cond, [15, 20, 25]), np.choose(cond, [2, 3.5, 5]))
    pc = np.choose(cond, [0.04, 0.15, 0.40])
    return dict(cond=cond, age=age, hr=hr, sbp=sbp, spo2=spo2, temp=temp, rr=rr,
                chest_pain=(rng.random(n) < pc).astype(int),
                shortness_of_breath=(rng.random(n) < np.choose(cond, [0.04, 0.2, 0.45])).astype(int),
                abdominal_pain=(rng.random(n) < np.choose(cond, [0.15, 0.2, 0.15])).astype(int),
                headache=(rng.random(n) < np.choose(cond, [0.12, 0.12, 0.08])).astype(int),
                altered_consciousness=(rng.random(n) < np.choose(cond, [0.0, 0.01, 0.07])).astype(int))


def _clip(d: Dict[str, np.ndarray]) -> None:
    d["hr"] = np.clip(d["hr"], 35, 190).round()
    d["sbp"] = np.clip(d["sbp"], 55, 230).round()
    d["spo2"] = np.clip(d["spo2"], 70, 100).round()
    d["temp"] = np.clip(d["temp"], 34, 41.5).round(1)
    d["rr"] = np.clip(d["rr"], 6, 40).round()


def make_static_dataset(n: int = 8000, seed: int = 0, label_noise: float = 1.3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = _condition_draw(rng, n)
    _clip(d)
    df = pd.DataFrame({k: d[k] for k in STATIC_FEATURES})
    df["risk"] = to_level(static_score(df) + rng.normal(0, label_noise, n))
    return df


def make_sequence_dataset(n: int = 8000, seed: int = 1, label_noise: float = 1.3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X[n,T,5], age[n], y[n]).  Each patient follows a trend (improving / stable / worsening).

    The label is the risk level of ``current score + SEQ_BONUS * deterioration`` where deterioration is the
    score increase between the first and last reading: *how fast the patient is getting worse matters*.
    """
    rng = np.random.default_rng(seed)
    d = _condition_draw(rng, n)
    # trend: -1 improving, 0 stable, +1 worsening, with a magnitude
    trend = rng.choice([-1, 0, 1], size=n, p=[0.15, 0.45, 0.40])
    mag = rng.uniform(0.5, 1.6, n) * trend
    T = SEQ_LEN
    t = np.arange(T)[None, :]
    # per-step drift of each channel when worsening (sign flips when improving)
    drift = dict(hr=7.0, sbp=-6.5, spo2=-1.6, rr=1.6, temp=0.18)
    # the series ends at the drawn "current" state, so earlier points are current - drift*(T-1-t)
    chans = {}
    for ch in SEQ_CHANNELS:
        end = d[ch][:, None]
        chans[ch] = end - (drift[ch] * mag)[:, None] * (T - 1 - t) + rng.normal(0, {"hr": 2.5, "sbp": 2.5, "spo2": 0.5, "rr": 0.7, "temp": 0.06}[ch], (n, T))
    X = np.stack([chans[c] for c in SEQ_CHANNELS], axis=2)
    X[:, :, 0] = np.clip(X[:, :, 0], 35, 190).round()
    X[:, :, 1] = np.clip(X[:, :, 1], 55, 230).round()
    X[:, :, 2] = np.clip(X[:, :, 2], 70, 100).round()
    X[:, :, 3] = np.clip(X[:, :, 3], 6, 40).round()
    X[:, :, 4] = np.clip(X[:, :, 4], 34, 41.5).round(1)
    age = d["age"]
    sym = symptom_score(age, d["chest_pain"], d["shortness_of_breath"], d["abdominal_pain"], d["headache"], d["altered_consciousness"])
    first = vital_score(age, X[:, 0, 0], X[:, 0, 1], X[:, 0, 2], X[:, 0, 4], X[:, 0, 3])
    last = vital_score(age, X[:, -1, 0], X[:, -1, 1], X[:, -1, 2], X[:, -1, 4], X[:, -1, 3])
    score = last + sym + SEQ_BONUS * np.maximum(0, last - first) + rng.normal(0, label_noise, n)
    return X.astype("float32"), age.astype("float32"), to_level(score)


def last_step_frame(X: np.ndarray, age: np.ndarray) -> pd.DataFrame:
    """Static view of a sequence (only the most recent reading) — the classical-ML baseline for the DL comparison."""
    last = X[:, -1, :]
    df = pd.DataFrame(last, columns=SEQ_CHANNELS)
    df.insert(0, "age", age)
    return df
