"""Rotating 3-D UMAP GIFs comparing three walking-bout pipelines per group.

Pipelines
  1. model                -- trained classifier bouts (min_bout=20), nothing removed
  2. model + heuristic rules -- same bouts, keeping only UMAP windows that pass
                             both of the heuristic's per-frame rules:
                               * angle between body axis (thorax->head) and the
                                 head's frame-to-frame movement < 30 deg
                               * Gaussian-smoothed (sigma=1) thorax speed > 2 mm/s
                             with single failing frames forgiven (the heuristic's
                             max_gap=1). The heuristic's 20-frame minimum bout
                             length is not applied (windows need 13 frames).
  3. heuristic            -- get_frames_when_walking_forward(frame_req=20, units="mm",
                             sigma=1, max_gap=1)

Settings match umap_analysis.ipynb: 2000 random windows per group (or every
available window if there are fewer, as can happen in pipeline 2), HALF_WINDOW=6,
n_neighbors=30, min_dist=0, coloured by mean legs in swing (0-3).

Run from the repo root:  poetry run python analysis/make_pipeline_umap_gifs.py
Outputs: analysis/figures/umap_pipeline_gifs/
"""
from __future__ import annotations

import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sleap_io as sio
from matplotlib.animation import FuncAnimation, PillowWriter

from fla import (build_umap_dataset, compute_window_coloring, detect_walking_bouts,
                 fit_umap, get_bodypart_coords, load_model, normalize_window_vectors)
from fla.constants import FPS, PX_PER_MM
from fla.embedding import _sampleable_frames
from fla.locomotion import _thorax_displacements
from fla.walkml.labels import binary_to_ranges, ranges_to_binary

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "figures" / "umap_pipeline_gifs"
GROUPS = {
    "Old Males": "old_male_slps",
    "Young Males": "young_male_slps",
    "Old Females": "old_female_slps",
    "Young Females": "young_female_slps",
}
HALF_WINDOW = 6
NUM_SAMPLES = 2000
N_NEIGHBORS = 30
MIN_DIST = 0.0
HEURISTIC = {"frame_req": 20, "units": "mm", "sigma": 1, "max_gap": 1}
STRAIGHT_MAX_GAP = HEURISTIC["max_gap"]   # failing frames forgiven inside a run
MODEL = {"min_bout": 20}
PIPELINES = ["1. Model", "2. Model + heuristic angle & speed rules", "3. Heuristic"]
N_FRAMES, FPS_GIF = 72, 12          # 5 degrees per frame, 6-second loop


def load_group(folder: str) -> list:
    flies = []
    for slp in sorted((ROOT / "slps" / folder).glob("*.slp")):
        labels = sio.load_slp(str(slp), open_videos=False)
        trx = labels.numpy()
        n_tracks = int((~np.all(np.isnan(trx), axis=(0, 2, 3))).sum())
        flies += [get_bodypart_coords(labels, t, smoothing=False) for t in range(n_tracks)]
    return flies


def heuristic_rule_frames(fly: dict) -> np.ndarray:
    """Frames passing the heuristic's per-frame rules (see get_frames_when_walking_forward):
    moving forward (angle < 30 deg) AND smoothed thorax speed > 2 mm/s."""
    head, thorax = fly["head1"], fly["thorax1"]
    direction = head - thorax
    movement = np.vstack([[np.nan, np.nan], np.diff(head, axis=0)])
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(direction * movement, axis=1) / (
            np.linalg.norm(direction, axis=1) * np.linalg.norm(movement, axis=1))
        forward = np.degrees(np.arccos(np.clip(cos, -1, 1))) < 30
        disp = _thorax_displacements(thorax, HEURISTIC["sigma"])        # px/frame, smoothed
        fast = disp * FPS > 2.0 * PX_PER_MM
    return forward & fast & ~np.isnan(cos) & ~np.isnan(disp)


def pipeline_bouts(flies: list, model: dict) -> dict:
    model_b = [detect_walking_bouts(f, "model", model, **MODEL) for f in flies]
    straight_b = []
    for f, b in zip(flies, model_b):
        in_model = ranges_to_binary(b, len(f["thorax1"]))
        ok = in_model & heuristic_rule_frames(f)
        # Forgive runs of <= STRAIGHT_MAX_GAP failing frames between passing frames,
        # as long as they are inside a model bout (like the heuristic's max_gap).
        runs = binary_to_ranges(ok)
        for (s0, e0), (s1, _) in zip(runs[:-1], runs[1:]):
            if s1 - e0 <= STRAIGHT_MAX_GAP and in_model[e0:s1].all():
                ok[e0:s1] = True
        runs = binary_to_ranges(ok)
        # A window is 2*HALF_WINDOW+1 frames; runs at least that long hold whole windows.
        straight_b.append(runs[(runs[:, 1] - runs[:, 0]) >= 2 * HALF_WINDOW + 1])
    heur_b = [detect_walking_bouts(f, "heuristic", **HEURISTIC) for f in flies]
    return dict(zip(PIPELINES, (model_b, straight_b, heur_b)))


def embed(flies: list, bouts: list) -> tuple:
    random.seed(0)
    # Same count build_umap_dataset uses (also drops windows touching tracking gaps).
    n_avail = sum(len(_sampleable_frames(f, HALF_WINDOW, 0, 1.0, 0, b)) for f, b in zip(flies, bouts))
    vec, wr, fs = build_umap_dataset(flies, half_window=HALF_WINDOW, sampling="random",
                                     num_samples=min(NUM_SAMPLES, n_avail), bouts=bouts)
    gait = compute_window_coloring(flies, wr, fs, movement_parameter="gait")
    emb = fit_umap(normalize_window_vectors(vec), n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST)
    walk_frames = sum(int(ranges_to_binary(b, len(f["thorax1"])).sum()) for f, b in zip(flies, bouts))
    return emb, gait, {"windows": len(vec), "available_windows": n_avail, "walking_frames": walk_frames}


def animate(panels: list, path: Path, ncols: int, title: str | None = None) -> None:
    """panels: list of (title, embedding, gait). Rotates all panels together."""
    nrows = int(np.ceil(len(panels) / ncols))
    fig = plt.figure(figsize=(4.2 * ncols, 4.2 * nrows + (0.5 if title else 0)))
    axes, sc = [], None
    for i, (ptitle, emb, gait) in enumerate(panels):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        sc = ax.scatter(emb[:, 0], emb[:, 1], emb[:, 2], c=gait, cmap="viridis",
                        vmin=0, vmax=3, s=1.5, alpha=0.85, depthshade=False)
        ax.set_title(ptitle, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_box_aspect((np.ptp(emb[:, 0]), np.ptp(emb[:, 1]), np.ptp(emb[:, 2])))
        axes.append(ax)
    fig.subplots_adjust(left=0.01, right=0.9, bottom=0.02, top=0.9 if title else 0.95,
                        wspace=0.02, hspace=0.08)
    cax = fig.add_axes([0.92, 0.2, 0.015, 0.6])
    fig.colorbar(sc, cax=cax, label="Mean legs in swing")
    if title:
        fig.suptitle(title, fontsize=13)

    def update(k):
        for ax in axes:
            ax.view_init(elev=20, azim=k * 360 / N_FRAMES)
        return axes

    FuncAnimation(fig, update, frames=N_FRAMES).save(path, writer=PillowWriter(fps=FPS_GIF), dpi=75)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    print(f"Model trained {model['created']} on {model['n_frames']:,} labelled frames\n")
    results = {}
    for group, folder in GROUPS.items():
        flies = load_group(folder)
        print(f"{group}: {len(flies)} flies")
        for pipe, bouts in pipeline_bouts(flies, model).items():
            emb, gait, info = embed(flies, bouts)
            results[(group, pipe)] = (emb, gait)
            print(f"  {pipe:34s} walking frames {info['walking_frames']:8,}  "
                  f"available windows {info['available_windows']:8,}  sampled {info['windows']:,}")
        np.savez_compressed(OUT / f"{group.lower().replace(' ', '_')}_embeddings.npz",
                            **{f"{p.split('.')[0]}_emb": results[(group, p)][0] for p in PIPELINES},
                            **{f"{p.split('.')[0]}_gait": results[(group, p)][1] for p in PIPELINES})
        animate([(p, *results[(group, p)]) for p in PIPELINES],
                OUT / f"{group.lower().replace(' ', '_')}_pipelines.gif", ncols=3, title=group)
        print(f"  -> {group.lower().replace(' ', '_')}_pipelines.gif\n")

    overview = [(f"{g}\n{p}", *results[(g, p)]) for g in GROUPS for p in PIPELINES]
    animate(overview, OUT / "all_groups_pipelines.gif", ncols=3)
    print("  -> all_groups_pipelines.gif")


if __name__ == "__main__":
    main()
