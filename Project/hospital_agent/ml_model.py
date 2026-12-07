"""Block 3a — classical Machine Learning: risk level from the *current* structured patient state."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data_gen import LEVELS, STATIC_FEATURES, make_static_dataset

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
SEED = 42

SYMPTOM_MAP = {"ChestPain": "chest_pain", "ShortnessOfBreath": "shortness_of_breath", "AbdominalPain": "abdominal_pain",
               "Headache": "headache", "AlteredConsciousness": "altered_consciousness"}


def candidate_models() -> Dict[str, object]:
    return {
        "DecisionTree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=3, class_weight="balanced",
                                               n_jobs=-1, random_state=SEED),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(C=3, probability=True, class_weight="balanced", random_state=SEED)),
    }


def metrics(y_true, y_pred) -> Dict:
    """Accuracy, macro-F1, confusion matrix, per-class report and the share of *under-triaged* patients (predicted lower than true)."""
    return dict(accuracy=float(accuracy_score(y_true, y_pred)), macro_f1=float(f1_score(y_true, y_pred, average="macro")),
                under_triage_rate=float(np.mean(np.asarray(y_pred) < np.asarray(y_true))),
                confusion_matrix=confusion_matrix(y_true, y_pred, labels=range(4)).tolist(),
                report=classification_report(y_true, y_pred, labels=range(4), target_names=LEVELS, output_dict=True, zero_division=0))


def calibration(proba: np.ndarray, y_true: np.ndarray) -> Dict:
    """Accuracy of the predictions grouped by their confidence (is a high probability trustworthy?)."""
    conf, pred = proba.max(1), proba.argmax(1)
    out = {}
    for lo, hi in [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        out[f"{lo:.1f}-{hi:.1f}"] = dict(n=int(m.sum()), accuracy=float((pred == y_true)[m].mean()) if m.any() else None)
    return out


class RiskML:
    """Wraps the trained classifier; turns a ``Patient`` into a (level, probability, all probabilities) prediction."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls) -> "RiskML":
        path = MODEL_DIR / "risk_ml.joblib"
        return cls(joblib.load(path)) if path.exists() else train()[0]

    def save(self) -> None:
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(self.model, MODEL_DIR / "risk_ml.joblib", compress=3)

    @staticmethod
    def features(p) -> pd.DataFrame:
        row = dict(age=p.age, hr=p.hr, sbp=p.sbp, spo2=p.spo2, temp=p.temp, rr=p.rr)
        row.update({col: int(sym in p.symptoms) for sym, col in SYMPTOM_MAP.items()})
        return pd.DataFrame([row])[STATIC_FEATURES]

    def predict(self, p) -> Tuple[str, float, List[float]]:
        proba = self.model.predict_proba(self.features(p))[0]
        i = int(np.argmax(proba))
        return LEVELS[i], float(proba[i]), proba.tolist()


def train(n: int = 8000) -> Tuple[RiskML, Dict]:
    """Compare the five candidate models by 5-fold CV on the training split, keep the best, evaluate it once on the test split."""
    df = make_static_dataset(n=n, seed=0)
    X, y = df[STATIC_FEATURES], df["risk"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, fitted = {}, {}
    for name, m in candidate_models().items():
        cv_f1 = cross_val_score(m, Xtr, ytr, cv=cv, scoring="f1_macro", n_jobs=1)
        m.fit(Xtr, ytr)
        results[name] = dict(cv_macro_f1_mean=float(cv_f1.mean()), cv_macro_f1_std=float(cv_f1.std()), **metrics(yte, m.predict(Xte)))
        fitted[name] = m
    best = max(results, key=lambda k: results[k]["cv_macro_f1_mean"])  # selection on CV only (test set untouched)
    model = fitted[best]
    report = dict(dataset=dict(n=n, class_distribution={LEVELS[i]: int((y == i).sum()) for i in range(4)}, train=len(Xtr), test=len(Xte)),
                  selected=best, models=results, calibration=calibration(model.predict_proba(Xte), yte.values))
    if hasattr(model, "feature_importances_"):
        report["feature_importance"] = dict(sorted(zip(STATIC_FEATURES, map(float, model.feature_importances_)), key=lambda t: -t[1]))
    return RiskML(model), report
