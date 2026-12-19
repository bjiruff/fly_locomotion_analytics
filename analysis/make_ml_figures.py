"""README figures for the machine-learning walking classifier.

  docs/figures/labeler.png        -- screenshot of the labelling GUI (fla-walk-label)
  docs/figures/model_validation.png -- cross-validated agreement with hand labels,
                                       model vs. heuristic (from the saved model's
                                       cv_report, held out by video)

Run from the repo root:  poetry run python analysis/make_ml_figures.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fla import load_model
from fla.walkml import LabelStore

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"


def labeler_screenshot(slp_key: str, track: int, frame: int, window_s: float = 6.0) -> None:
    from PySide6.QtWidgets import QApplication
    from fla.walkml.labeler import LabelerWindow
    app = QApplication.instance() or QApplication([])
    win = LabelerWindow()                       # real labels and model, read-only use
    win.resize(1100, 1000)
    win.show()
    win.open_slp(ROOT / slp_key)
    win.fly_combo.setCurrentIndex(track)
    win.speed_plot.window_s = window_s
    win.zoom = False
    win.set_frame(frame)
    app.processEvents()
    win.grab().save(str(OUT / "labeler.png"))
    win.hide()


def validation_figure() -> None:
    model = load_model()
    r = model["cv_report"]
    if r is None:
        raise ValueError("The saved model has no cross-validation report; retrain without --no-cv.")
    store = LabelStore()
    n_flies = len(model["trained_on"])
    n_videos = len({k[0] for k in model["trained_on"]})

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(metrics))
    for k, (name, key, color) in enumerate([("Heuristic", "heuristic", "#9a9a9a"),
                                            ("ML model", "model_tuned", "#6a3d9a")]):
        vals = [r[key][m] for m in metrics]
        bars = axs[0].bar(x + (k - 0.5) * 0.38, vals, 0.38, label=name, color=color)
        axs[0].bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    axs[0].set_xticks(x, ["Precision", "Recall", "F1"])
    axs[0].set_ylim(0, 1.2)
    axs[0].set_ylabel("Agreement with hand labels")
    axs[0].legend(frameon=False, loc="upper center", ncol=2)
    axs[0].set_title(f"Frame-level, {r['n_splits']}-fold CV held out by {r['grouping']}", fontsize=9)

    pf = r["per_fly"]
    for f in pf:
        if np.isfinite(f["model_f1"]) and np.isfinite(f["heuristic_f1"]):
            axs[1].plot([0, 1], [f["heuristic_f1"], f["model_f1"]], color="#bbbbbb", lw=1, zorder=1)
    axs[1].scatter(np.zeros(len(pf)), [f["heuristic_f1"] for f in pf], color="#9a9a9a", zorder=2)
    axs[1].scatter(np.ones(len(pf)), [f["model_f1"] for f in pf], color="#6a3d9a", zorder=2)
    axs[1].set_xticks([0, 1], ["Heuristic", "ML model"])
    axs[1].set_xlim(-0.4, 1.4)
    axs[1].set_ylim(0, 1.05)
    axs[1].set_ylabel("F1 per labelled fly")
    axs[1].set_title("Each line is one fly (held-out predictions)", fontsize=9)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
    c = store.counts()
    fig.suptitle(f"{c['region']:,} hand-labelled frames ({c['walk']:,} walking) from {n_flies} flies "
                 f"in {n_videos} videos", fontsize=9, y=0.02, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "model_validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    validation_figure()
    labeler_screenshot("slps/old_female_slps/IM061.slp", track=1, frame=4600)
    print(f"Saved figures to {OUT}")
