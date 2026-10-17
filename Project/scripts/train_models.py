"""Train and evaluate the ML and DL risk models; writes models/ and outputs/ (metrics + figures)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hospital_agent import dl_model, ml_model
from hospital_agent.data_gen import LEVELS

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)


def plot_cm(ax, cm, title):
    cm = np.array(cm)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), LEVELS, rotation=30)
    ax.set_yticks(range(4), LEVELS)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)


ml = ml_model.train()
print("ML selected:", ml["selected"])
for k, v in ml["models"].items():
    print(f"  {k:<20} cv F1 {v['cv_macro_f1_mean']:.3f}±{v['cv_macro_f1_std']:.3f} | test acc {v['accuracy']:.3f} macroF1 {v['macro_f1']:.3f} under-triage {v['under_triage_rate']:.3f}")
dl = dl_model.train()
print("GRU: acc %.3f macroF1 %.3f under-triage %.3f (best epoch %d)" % (dl["gru"]["accuracy"], dl["gru"]["macro_f1"], dl["gru"]["under_triage_rate"], dl["best_epoch"]))
for k, v in dl["baselines"].items():
    print(f"  {k}: acc {v['accuracy']:.3f} macroF1 {v['macro_f1']:.3f} under-triage {v['under_triage_rate']:.3f}")

fig, ax = plt.subplots(1, 4, figsize=(17, 4))
plot_cm(ax[0], ml["models"][ml["selected"]]["confusion_matrix"], f"ML: {ml['selected']} (static)")
plot_cm(ax[1], dl["baselines"]["RandomForest on LAST reading only (classical ML view)"]["confusion_matrix"], "RF on last reading only")
plot_cm(ax[2], dl["baselines"]["RandomForest on flattened 5 readings"]["confusion_matrix"], "RF on flattened sequence")
plot_cm(ax[3], dl["gru"]["confusion_matrix"], "GRU (sequence)")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrices.png", dpi=130)
h = dl["history"]
plt.figure(figsize=(5, 3.4))
plt.plot([x["train_loss"] for x in h], label="train")
plt.plot([x["val_loss"] for x in h], label="validation")
plt.axvline(dl["best_epoch"] - 1, ls="--", c="gray")
plt.xlabel("epoch"); plt.ylabel("weighted cross-entropy"); plt.legend(); plt.title("GRU training curve")
plt.tight_layout(); plt.savefig(OUT / "gru_training_curve.png", dpi=130)
if "feature_importance" in ml:
    plt.figure(figsize=(5.5, 3.5))
    fi = ml["feature_importance"]
    plt.barh(list(fi)[::-1], list(fi.values())[::-1])
    plt.title(f"{ml['selected']} feature importance"); plt.tight_layout(); plt.savefig(OUT / "ml_feature_importance.png", dpi=130)
summary = {"ml": {k: v for k, v in ml.items() if not k.startswith("_")}, "dl": {k: v for k, v in dl.items() if not k.startswith("_")}}
(OUT / "model_evaluation.json").write_text(json.dumps(summary, indent=1))
