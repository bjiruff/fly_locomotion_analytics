"""Train, evaluate and apply the gradient-boosted forward-walking classifier.

Typical use from a notebook::

    from fla.walkml import load_model, predict_walking_bouts
    model = load_model()                       # models/walk_model.joblib
    fwf = predict_walking_bouts(fly, model)    # same (N, 2) format as
                                               # get_frames_when_walking_forward

Training is done from the command line with ``fla-walk-train`` (see train.py).

How the model works (short version)
-----------------------------------
Every frame becomes one row of ~140 numbers (see features.py). The model is a
*gradient-boosted decision tree ensemble* (scikit-learn's
HistGradientBoostingClassifier): it builds a few hundred small decision trees,
each one correcting the mistakes of the ones before it, and outputs a
probability that the frame is forward walking. Those per-frame probabilities
are lightly smoothed in time, thresholded, and turned into bouts by bridging
short gaps and dropping bouts that are too short.
"""
from __future__ import annotations

import datetime as _dt
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from ..locomotion import get_frames_when_walking_forward
from .features import FEATURE_VERSION, compute_features
from .labels import LabelStore, binary_to_ranges, find_project_root, ranges_to_binary

DEFAULT_POSTPROCESS = {"prob_sigma": 2.0, "threshold": 0.5, "min_bout": 5, "max_gap": 2}


def default_model_path() -> Path:
    return find_project_root() / "models" / "walk_model.joblib"


def _cache_dir() -> Path:
    return find_project_root() / ".cache" / "walkml"


# ── data loading ───────────────────────────────────────────────────────────────

def load_fly(slp_path: str | Path, track: int, labels=None) -> dict:
    """Load one fly's coordinate dict (same settings as the analysis notebook)."""
    import sleap_io as sio
    from ..kinematics import get_bodypart_coords
    if labels is None:
        labels = sio.load_slp(str(slp_path), open_videos=False)
    return get_bodypart_coords(labels, track, smoothing=False)


def fly_features(slp_path: str | Path, track: int, use_cache: bool = True):
    """(X, names, heuristic_mask, fly_valid_mask) for one fly, cached on disk.

    The cache key includes the .slp modification time and FEATURE_VERSION, so
    it refreshes automatically when either changes.
    """
    slp_path = Path(slp_path)
    mtime = int(slp_path.stat().st_mtime)
    cache = _cache_dir() / f"{slp_path.stem}_t{track}_v{FEATURE_VERSION}m2_{mtime}.npz"
    if use_cache and cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["X"], list(d["names"]), d["heuristic"], d["valid"]

    fly = load_fly(slp_path, track)
    X, names = compute_features(fly)
    heur = ranges_to_binary(get_frames_when_walking_forward(fly), len(X))
    valid = _valid_frames(fly)
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=X, names=np.array(names), heuristic=heur, valid=valid)
    return X, names, heur, valid


def _valid_frames(fly: dict) -> np.ndarray:
    """Frames that may be called walking (prediction is forced off elsewhere).

    Same exclusions as get_frames_when_walking_forward: head or thorax
    untracked, or the smoothed thorax displacement is NaN (smoothing spreads a
    tracking gap a few frames either side, and frame 0 has no displacement).
    This keeps NaN out of bout averages such as get_average_speed_for_ranges.
    """
    from ..locomotion import _thorax_displacements
    disp = _thorax_displacements(fly["thorax1"], sigma=1)
    return ~(np.isnan(fly["head1"]).any(axis=1) | np.isnan(fly["thorax1"]).any(axis=1)
             | np.isnan(disp))


# ── post-processing ────────────────────────────────────────────────────────────

def postprocess(prob: np.ndarray, valid: Optional[np.ndarray] = None,
                prob_sigma: float = 2.0, threshold: float = 0.5,
                min_bout: int = 5, max_gap: int = 2) -> np.ndarray:
    """Per-frame probabilities -> boolean walking mask.

    1. Gaussian-smooth the probabilities (sigma in frames).
    2. Threshold.
    3. Bridge gaps of <= max_gap frames between bouts.
    4. Drop bouts shorter than min_bout frames.
    """
    p = gaussian_filter1d(prob.astype(float), prob_sigma) if prob_sigma > 0 else prob
    mask = p >= threshold
    if valid is not None:
        mask &= valid
    ranges = binary_to_ranges(mask)
    if len(ranges) == 0:
        return mask
    merged = [list(ranges[0])]
    for s, e in ranges[1:]:
        if s - merged[-1][1] <= max_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = np.zeros_like(mask)
    for s, e in merged:
        if e - s >= min_bout:
            out[s:e] = True
    if valid is not None:
        out &= valid
    return out


# ── training ───────────────────────────────────────────────────────────────────

def make_classifier(random_state: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        class_weight="balanced",   # walking and non-walking count equally
        early_stopping=False,      # random validation splits leak between adjacent frames
        random_state=random_state,
    )


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return {"precision": prec, "recall": rec, "f1": f1,
            "accuracy": (tp + tn) / max(len(y_true), 1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


class Dataset:
    """Feature matrices for every labelled fly, kept whole for post-processing."""

    def __init__(self, store: LabelStore, use_cache: bool = True, verbose: bool = True):
        self.flies: List[dict] = []
        self.names: Optional[List[str]] = None
        for slp_key, track in sorted(store.keys()):
            path = store.resolve(slp_key)
            if not path.exists():
                print(f"  ! skipping {slp_key} (file not found)")
                continue
            if verbose:
                print(f"  loading {slp_key} fly {track} ...", flush=True)
            X, names, heur, valid = fly_features(path, track, use_cache)
            y = store.frame_labels(slp_key, track, len(X))
            self.names = names
            self.flies.append({"key": (slp_key, track), "video": slp_key,
                               "X": X, "y": y, "heuristic": heur, "valid": valid})

    def stack(self, idx: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for i in idx:
            f = self.flies[i]
            m = f["y"] >= 0
            Xs.append(f["X"][m])
            ys.append(f["y"][m])
        return np.vstack(Xs), np.concatenate(ys)


def _cv_groups(ds: Dataset, block: int = 600) -> Tuple[List[Tuple[int, np.ndarray]], np.ndarray, str]:
    """Group labelled frames for cross-validation.

    Neighbouring frames are nearly identical, so frames from the same stretch
    of video must never be split between train and test (the score would be
    wildly optimistic). Preferred: hold out whole videos. With fewer than 3
    labelled videos, fall back to 10-second blocks.
    """
    videos = sorted({f["video"] for f in ds.flies})
    rows, groups = [], []
    for i, f in enumerate(ds.flies):
        idx = np.where(f["y"] >= 0)[0]
        rows.append((i, idx))
        if len(videos) >= 3:
            groups.append(np.full(len(idx), videos.index(f["video"])))
        else:
            groups.append(i * 1_000_000 + idx // block)
    mode = "video" if len(videos) >= 3 else "10-second block"
    return rows, np.concatenate(groups), mode


def cross_validate(ds: Dataset, n_splits: int = 5, verbose: bool = True) -> dict:
    """Out-of-fold evaluation of model vs. the hand-written heuristic."""
    rows, groups, mode = _cv_groups(ds)
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("Need labels from at least 2 groups to cross-validate.")
    if verbose:
        print(f"\nCross-validating with {n_splits} folds, grouped by {mode}.")
        if mode != "video":
            print("  (Label flies in >= 3 different videos for an honest 'new video' score.)")

    # Flat index of every labelled frame -> (fly, frame)
    flat = np.concatenate([np.column_stack([np.full(len(ix), i), ix]) for i, ix in rows])
    oof_prob = [np.full(len(f["X"]), np.nan) for f in ds.flies]

    def gather(sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        fis = np.unique(sub[:, 0])
        X = np.vstack([ds.flies[fi]["X"][sub[sub[:, 0] == fi, 1]] for fi in fis])
        y = np.concatenate([ds.flies[fi]["y"][sub[sub[:, 0] == fi, 1]] for fi in fis])
        return X, y

    # For unlabelled frames (only seen through temporal smoothing) use the
    # fold that tested most of that fly's frames.
    fill = [None] * len(ds.flies)
    fill_n = [0] * len(ds.flies)
    for k, (tr, te) in enumerate(GroupKFold(n_splits).split(flat, groups=groups)):
        Xtr, ytr = gather(flat[tr])
        clf = make_classifier().fit(Xtr, ytr)
        test = flat[te]
        for fi in np.unique(test[:, 0]):
            # Score the whole fly so temporal smoothing sees real neighbours,
            # then keep only this fold's test frames.
            p = clf.predict_proba(ds.flies[fi]["X"])[:, 1]
            frames = test[test[:, 0] == fi, 1]
            oof_prob[fi][frames] = p[frames]
            if len(frames) > fill_n[fi]:
                fill[fi], fill_n[fi] = p, len(frames)
        if verbose:
            print(f"  fold {k + 1}/{n_splits}: trained on {len(ytr):,} frames, "
                  f"tested on {len(te):,}", flush=True)

    traces = []
    for fi in range(len(ds.flies)):
        trace = fill[fi].copy()
        tested = ~np.isnan(oof_prob[fi])
        trace[tested] = oof_prob[fi][tested]
        traces.append(trace)

    def evaluate(params: dict) -> dict:
        yt, yp = [], []
        for f, trace in zip(ds.flies, traces):
            m = f["y"] >= 0
            pred = postprocess(trace, f["valid"], **params)
            yt.append(f["y"][m] == 1)
            yp.append(pred[m])
        return _binary_metrics(np.concatenate(yt), np.concatenate(yp))

    default = evaluate(DEFAULT_POSTPROCESS)
    best_thr, best = DEFAULT_POSTPROCESS["threshold"], default
    for thr in np.arange(0.2, 0.81, 0.05):
        r = evaluate({**DEFAULT_POSTPROCESS, "threshold": float(thr)})
        if r["f1"] > best["f1"] + 1e-4:
            best_thr, best = float(round(thr, 2)), r

    yt = np.concatenate([f["y"][f["y"] >= 0] == 1 for f in ds.flies])
    yh = np.concatenate([f["heuristic"][f["y"] >= 0] for f in ds.flies])
    heuristic = _binary_metrics(yt, yh)

    per_fly = []
    for f, trace in zip(ds.flies, traces):
        m = f["y"] >= 0
        pred = postprocess(trace, f["valid"], **{**DEFAULT_POSTPROCESS, "threshold": best_thr})
        per_fly.append({"key": f["key"], "n": int(m.sum()),
                        "model_f1": _binary_metrics(f["y"][m] == 1, pred[m])["f1"],
                        "heuristic_f1": _binary_metrics(f["y"][m] == 1, f["heuristic"][m])["f1"]})

    return {"grouping": mode, "n_splits": n_splits, "model_default": default,
            "best_threshold": best_thr, "model_tuned": best,
            "heuristic": heuristic, "per_fly": per_fly}


def train(store: LabelStore, out_path: str | Path | None = None, run_cv: bool = True,
          use_cache: bool = True, verbose: bool = True) -> dict:
    """Train on every labelled frame, optionally cross-validate, save the model."""
    if verbose:
        print("Loading labelled flies:")
    ds = Dataset(store, use_cache=use_cache, verbose=verbose)
    if not ds.flies:
        raise ValueError(f"No training regions found in {store.path}")
    X, y = ds.stack(range(len(ds.flies)))
    if verbose:
        print(f"\n{len(y):,} training frames: {int(y.sum()):,} walking / {int((y == 0).sum()):,} not walking")
    if y.min() == y.max():
        raise ValueError("Need both walking and not-walking frames in your training regions.")

    report = cross_validate(ds, verbose=verbose) if run_cv else None
    post = dict(DEFAULT_POSTPROCESS)
    if report:
        post["threshold"] = report["best_threshold"]

    if verbose:
        print("\nFitting final model on all labels ...", flush=True)
    clf = make_classifier().fit(X, y)
    bundle = {
        "model": clf,
        "feature_names": ds.names,
        "feature_version": FEATURE_VERSION,
        "postprocess": post,
        "trained_on": [f["key"] for f in ds.flies],
        "n_frames": int(len(y)),
        "cv_report": report,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    out_path = Path(out_path) if out_path else default_model_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    load_model.cache_clear()
    if verbose:
        print(f"Saved model to {out_path}")
    return bundle


# ── inference ──────────────────────────────────────────────────────────────────

@lru_cache(maxsize=4)
def _load_cached(path: str, mtime: float) -> dict:
    return joblib.load(path)


def load_model(path: str | Path | None = None) -> dict:
    path = Path(path) if path else default_model_path()
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `fla-walk-train` first.")
    bundle = _load_cached(str(path), path.stat().st_mtime)
    if bundle["feature_version"] != FEATURE_VERSION:
        raise ValueError("Model was trained with an older feature set; retrain it.")
    return bundle


load_model.cache_clear = _load_cached.cache_clear  # type: ignore[attr-defined]


def predict_walking_proba(fly: dict, model: dict | None = None) -> np.ndarray:
    """Per-frame probability (0-1) that the fly is walking forward."""
    model = model or load_model()
    X, names = compute_features(fly)
    if names != model["feature_names"]:
        raise ValueError("Feature mismatch between model and code; retrain the model.")
    p = model["model"].predict_proba(X)[:, 1]
    p[~_valid_frames(fly)] = 0.0
    return p


def detect_walking_bouts(fly: dict, method: str = "model", model: dict | None = None,
                         **params) -> np.ndarray:
    """Forward-walking bouts from either detector, so analyses switch with one setting.

    Args:
        fly: Dict from get_bodypart_coords.
        method: "model" (trained classifier, see predict_walking_bouts) or
            "heuristic" (get_frames_when_walking_forward).
        model: Bundle from load_model(); default model if omitted. Ignored for "heuristic".
        **params: Passed to the chosen detector. For "model": threshold,
            prob_sigma, min_bout, max_gap. For "heuristic": frame_req, units,
            sigma, max_gap.
    Returns:
        (N, 2) int array of [start, end) frame indices.
    """
    if method == "model":
        return predict_walking_bouts(fly, model, **params)
    if method == "heuristic":
        return get_frames_when_walking_forward(fly, **params)
    raise ValueError('method must be "model" or "heuristic".')


def predict_walking_bouts(fly: dict, model: dict | None = None, **postprocess_overrides) -> np.ndarray:
    """Drop-in replacement for get_frames_when_walking_forward.

    Args:
        fly: Dict from get_bodypart_coords.
        model: Bundle from load_model(); loads the default model if omitted.
        **postprocess_overrides: threshold, prob_sigma, min_bout, max_gap.
    Returns:
        (N, 2) int array of [start, end) frame indices.
    """
    model = model or load_model()
    prob = predict_walking_proba(fly, model)
    params = {**model["postprocess"], **postprocess_overrides}
    return binary_to_ranges(postprocess(prob, _valid_frames(fly), **params))
