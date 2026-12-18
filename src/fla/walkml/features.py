"""Per-frame features for the forward-walking classifier.

Every feature is computed for every frame of one fly so the classifier can
score a whole recording at once. Features are built from the dict returned by
:func:`fla.get_bodypart_coords` and fall into three families:

1. Body motion   -- speed, forward/lateral velocity in the fly's own frame,
                    turning rate, heading-vs-movement angle, net displacement.
2. Posture       -- apparent body length (shrinks when the fly tilts onto the
                    wall), leg positions, foreleg-to-head distance (grooming),
                    distance to the arena wall.
3. Leg activity  -- leg velocities in the body frame, fraction of legs in
                    swing, tripod/tetrapod coordination.

Each "base" signal is then summarised over several centred time windows
(rolling mean and standard deviation), because a single frame says little
about whether the fly is walking but ~0.25-0.5 s of context says a lot.

Missing values stay NaN: scikit-learn's HistGradientBoostingClassifier handles
NaN natively, so there is no need to impute.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from ..constants import FPS, PX_PER_MM, TETRAPOD_STANCES, TRIPOD_STANCES
from ..kinematics import estimate_arena

LEG_KEYS = [
    "ego_hindlegR1", "ego_midlegR1", "ego_forelegR1",
    "ego_hindlegL1", "ego_midlegL1", "ego_forelegL1",
]

# Centred windows (in frames) for rolling summaries: ~83 ms, 250 ms, 500 ms at 60 fps.
WINDOWS = (5, 15, 31)
# Half-widths (frames) for net-displacement features.
DISPLACEMENT_LAGS = (5, 15, 30)

FEATURE_VERSION = 1


# ── helpers ────────────────────────────────────────────────────────────────────

def _smooth(x: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """NaN-aware Gaussian smoothing along axis 0."""
    valid = ~np.isnan(x)
    filled = np.where(valid, x, 0.0)
    num = gaussian_filter1d(filled, sigma, axis=0, mode="nearest")
    den = gaussian_filter1d(valid.astype(float), sigma, axis=0, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < 0.5] = np.nan
    return out


def _rolling_mean_std(x: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """Centred, NaN-aware rolling mean and std. NaN where <half the window is valid."""
    valid = ~np.isnan(x)
    filled = np.where(valid, x, 0.0)
    n = uniform_filter1d(valid.astype(float), window, mode="constant") * window
    s = uniform_filter1d(filled, window, mode="constant") * window
    sq = uniform_filter1d(filled ** 2, window, mode="constant") * window
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        var = np.maximum(sq / n - mean ** 2, 0.0)
    bad = n < window / 2
    mean[bad] = np.nan
    var[bad] = np.nan
    return mean, np.sqrt(var)


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    """out[t] = x[t + k], NaN-padded."""
    out = np.full_like(x, np.nan)
    if k > 0:
        out[:-k] = x[k:]
    elif k < 0:
        out[-k:] = x[:k]
    else:
        out[:] = x
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / norm


# ── main entry point ───────────────────────────────────────────────────────────

def compute_features(fly: dict) -> Tuple[np.ndarray, List[str]]:
    """Compute the per-frame feature matrix for one fly.

    Args:
        fly: Dict from :func:`fla.get_bodypart_coords`. If it carries an
            ``"arena"`` entry (cx, cy, r) that is used for wall-distance
            features; otherwise the arena is estimated from this fly alone.
    Returns:
        (X, names): X has shape (n_frames, n_features), float32.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices -> NaN, fine
        return _compute_features(fly)


def _compute_features(fly: dict) -> Tuple[np.ndarray, List[str]]:
    thorax = fly["thorax1"].astype(float)
    head = fly["head1"].astype(float)
    n = len(thorax)
    bl_px = fly["body_length"]            # median-ish body length in px
    bl_mm = bl_px / PX_PER_MM

    base: Dict[str, np.ndarray] = {}      # signals that get rolling summaries
    single: Dict[str, np.ndarray] = {}    # features used as-is

    # ── body motion ──
    heading = _unit(head - thorax)
    vel = np.vstack([[np.nan, np.nan], np.diff(thorax, axis=0)]) * FPS / PX_PER_MM  # mm/s
    vel = _smooth(vel, 1.0)
    speed = np.linalg.norm(vel, axis=1)
    fwd = np.sum(vel * heading, axis=1)
    lat = heading[:, 0] * vel[:, 1] - heading[:, 1] * vel[:, 0]
    move_dir = _unit(vel)
    cos_hm = np.clip(np.sum(move_dir * heading, axis=1), -1, 1)
    heading_move_angle = np.degrees(np.arccos(cos_hm))
    heading_move_angle[speed < 0.5] = np.nan   # direction is meaningless when ~still

    prev_h = np.vstack([[np.nan, np.nan], heading[:-1]])
    cross = prev_h[:, 0] * heading[:, 1] - prev_h[:, 1] * heading[:, 0]
    dot = np.sum(prev_h * heading, axis=1)
    ang_vel = np.degrees(np.arctan2(cross, dot)) * FPS                  # deg/s
    ang_vel = _smooth(ang_vel[:, None], 1.0)[:, 0]

    base["speed_mm_s"] = speed
    base["speed_bl_s"] = speed / bl_mm
    base["fwd_vel_mm_s"] = fwd
    base["lat_vel_abs_mm_s"] = np.abs(lat)
    base["ang_vel_abs_deg_s"] = np.abs(ang_vel)
    base["heading_move_angle"] = heading_move_angle
    single["lat_vel_mm_s"] = lat
    single["ang_vel_deg_s"] = ang_vel

    for k in DISPLACEMENT_LAGS:
        disp = _shift(thorax, k) - _shift(thorax, -k)
        dt = 2 * k / FPS
        single[f"net_disp_fwd_{k}"] = np.sum(disp * heading, axis=1) / PX_PER_MM / dt
        single[f"net_disp_speed_{k}"] = np.linalg.norm(disp, axis=1) / PX_PER_MM / dt
        # straightness: net displacement / path length over the window
        path = uniform_filter1d(np.nan_to_num(speed), 2 * k + 1, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            single[f"straightness_{k}"] = single[f"net_disp_speed_{k}"] / path
        # heading change over the window
        h0, h1 = _shift(heading, -k), _shift(heading, k)
        single[f"heading_change_{k}"] = np.degrees(np.arccos(
            np.clip(np.sum(h0 * h1, axis=1), -1, 1)))

    # ── posture ──
    head_thorax = np.linalg.norm(head - thorax, axis=1) / bl_px
    abd = np.linalg.norm(fly["ego_abdomen1"], axis=1) / bl_px
    base["apparent_length"] = head_thorax + abd   # ~1 on the floor, shorter on the wall
    single["head_thorax_len"] = head_thorax
    single["abdomen_len"] = abd

    ego_head = fly["ego_head1"]
    for key in LEG_KEYS:
        leg = key.replace("ego_", "").replace("1", "")
        p = fly[key] / bl_px
        single[f"{leg}_x"] = p[:, 0]
        single[f"{leg}_y"] = p[:, 1]
    for side in "LR":
        d = np.linalg.norm(fly[f"ego_foreleg{side}1"] - ego_head, axis=1) / bl_px
        base[f"foreleg{side}_head_dist"] = d
        d = np.linalg.norm(fly[f"ego_hindleg{side}1"] - fly["ego_abdomen1"], axis=1) / bl_px
        single[f"hindleg{side}_abd_dist"] = d

    arena = fly.get("arena")
    if arena is None or np.any(np.isnan(arena)):
        arena = estimate_arena(thorax)
    cx, cy, r = arena
    radial = np.hypot(thorax[:, 0] - cx, thorax[:, 1] - cy)
    single["radial_frac"] = radial / r
    single["wall_dist_bl"] = (r - radial) / bl_px

    # ── leg activity ──
    ego_x = np.column_stack([fly[k][:, 0] for k in LEG_KEYS])
    ego_y = np.column_stack([fly[k][:, 1] for k in LEG_KEYS])
    dx = np.vstack([np.full((1, 6), np.nan), np.diff(ego_x, axis=0)])
    dy = np.vstack([np.full((1, 6), np.nan), np.diff(ego_y, axis=0)])
    dx_s = _smooth(dx, 1.0)
    leg_speed = np.hypot(dx, dy) * FPS / bl_px            # body lengths / s
    base["leg_speed_mean"] = np.nanmean(leg_speed, axis=1)
    base["leg_xvel_abs_mean"] = np.nanmean(np.abs(dx_s), axis=1) * FPS / bl_px
    base["foreleg_speed"] = np.nanmean(leg_speed[:, [2, 5]], axis=1)
    base["hindleg_speed"] = np.nanmean(leg_speed[:, [0, 3]], axis=1)

    # Swing = leg moving forward in the body frame (same >1 px/frame rule as fla.gait).
    swing = (dx_s > 1).astype(float)
    swing[np.isnan(dx_s)] = np.nan
    base["swing_frac"] = np.nanmean(swing, axis=1)
    row_valid = ~np.isnan(swing).any(axis=1)
    sw_int = np.nan_to_num(swing).astype(int)
    codes = sw_int @ (1 << np.arange(6))
    tri_codes = {sum(b << i for i, b in enumerate(s)) for s in TRIPOD_STANCES}
    tet_codes = {sum(b << i for i, b in enumerate(s)) for s in TETRAPOD_STANCES}
    tripod = np.isin(codes, list(tri_codes)).astype(float)
    tetrapod = np.isin(codes, list(tet_codes)).astype(float)
    tripod[~row_valid] = np.nan
    tetrapod[~row_valid] = np.nan
    base["tripod"] = tripod
    base["tetrapod"] = tetrapod
    # Antiphase of left/right legs in a segment is a hallmark of walking.
    for i, seg in enumerate(("hind", "mid", "fore")):
        single[f"{seg}_LR_xdiff"] = (ego_x[:, i] - ego_x[:, i + 3]) / bl_px

    # Per-leg oscillation amplitude (stepping) over two windows.
    for w in (15, 31):
        amps = np.column_stack([_rolling_mean_std(ego_x[:, j] / bl_px, w)[1] for j in range(6)])
        single[f"leg_x_osc_mean_w{w}"] = np.nanmean(amps, axis=1)
        single[f"leg_x_osc_min_w{w}"] = np.nanmin(amps, axis=1)

    # ── tracking quality ──
    nan_frames = fly.get("nan_frames")
    if nan_frames is None:
        nan_frames = np.zeros(n, dtype=bool)
    base["nan_frame"] = nan_frames.astype(float)

    # ── assemble ──
    cols: List[np.ndarray] = []
    names: List[str] = []
    for name, x in base.items():
        cols.append(x)
        names.append(name)
        for w in WINDOWS:
            m, s = _rolling_mean_std(x, w)
            cols += [m, s]
            names += [f"{name}_mean_w{w}", f"{name}_std_w{w}"]
    for name, x in single.items():
        cols.append(x)
        names.append(name)

    X = np.column_stack(cols).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X, names
