"""Storage for hand-labelled training data.

Labelling works in two layers per fly:

* **training regions** -- stretches of video you have reviewed. Only frames
  inside a region are used for training.
* **walk ranges** -- inside a region, the frames where the fly walks forward.

Every region frame that is NOT inside a walk range is trained as "not walking".
So you only mark walking; everything else you reviewed is negative
automatically. Two rules keep this consistent:

* adding a walk range also adds it to the regions (you looked at it), and
* removing part of a region also removes the walk ranges there.

Everything lives in one CSV (default ``labels/walking_labels.csv``):

    slp, track, start, end, label        (label = "region" or "walk")

``end`` is exclusive, like everywhere else in fla. ``track`` has the same
meaning as ``track_index`` in :func:`fla.get_bodypart_coords`.
"""
from __future__ import annotations

import copy
import csv
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

REGION = "region"
WALK = "walk"
LAYERS = (REGION, WALK)
FIELDS = ["slp", "track", "start", "end", "label"]


def find_project_root(start: Optional[Path] = None) -> Path:
    """Nearest parent directory containing pyproject.toml.

    Searches upward from ``start`` (default: the working directory), then from
    this package's own location, so notebooks and scripts find the project's
    labels/ and models/ folders wherever they are run from. Falls back to cwd.
    """
    starts = [start] if start is not None else [Path.cwd(), Path(__file__).parent]
    for s in starts:
        p = Path(s).resolve()
        for d in [p, *p.parents]:
            if (d / "pyproject.toml").exists():
                return d
    return Path.cwd().resolve()


def default_labels_path() -> Path:
    return find_project_root() / "labels" / "walking_labels.csv"


def _rel(path: str | Path, root: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


@dataclass
class Segment:
    start: int
    end: int      # exclusive


# ── interval-set helpers (lists of sorted, non-overlapping segments) ──────────

def _add(segs: List[Segment], start: int, end: int) -> List[Segment]:
    out = sorted(segs + [Segment(start, end)], key=lambda s: s.start)
    merged: List[Segment] = []
    for s in out:
        if merged and s.start <= merged[-1].end:      # overlapping or touching
            merged[-1].end = max(merged[-1].end, s.end)
        else:
            merged.append(Segment(s.start, s.end))
    return merged


def _remove(segs: List[Segment], start: int, end: int) -> List[Segment]:
    out: List[Segment] = []
    for s in segs:
        if s.end <= start or s.start >= end:
            out.append(s)
            continue
        if s.start < start:
            out.append(Segment(s.start, start))
        if s.end > end:
            out.append(Segment(end, s.end))
    return out


def _at(segs: List[Segment], frame: int) -> Optional[Segment]:
    for s in segs:
        if s.start <= frame < s.end:
            return s
    return None


class LabelStore:
    """Training regions and walk ranges for every (slp, track)."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_labels_path()
        self.root = find_project_root(self.path.parent)
        self._data: Dict[Tuple[str, int], Dict[str, List[Segment]]] = {}
        if self.path.exists():
            self.load()

    # ── io ──
    def load(self) -> None:
        self._data = {}
        legacy = False
        with open(self.path, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            key = (row["slp"], int(row["track"]))
            a, b, lab = int(row["start"]), int(row["end"]), row["label"]
            if lab == WALK:
                self._add_walk(key, a, b)
            elif lab in (REGION, "other"):        # "other" = old one-layer format
                self._layer(key, REGION)
                self._data[key][REGION] = _add(self._data[key][REGION], a, b)
            else:
                raise ValueError(f"Unknown label {lab!r} in {self.path}")
            legacy |= lab == "other"
        # Old files had no region rows: walk/other ranges were the reviewed frames.
        legacy |= bool(rows) and not any(r["label"] == REGION for r in rows)
        if legacy:
            backup = self.path.with_name(self.path.stem + ".v1_backup.csv")
            if not backup.exists():
                shutil.copy(self.path, backup)
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            for (slp, track), layers in sorted(self._data.items()):
                for lab in LAYERS:
                    for s in layers.get(lab, []):
                        w.writerow([slp, track, s.start, s.end, lab])
        os.replace(tmp, self.path)   # atomic: never leaves a half-written file

    # ── undo support ──
    def snapshot(self):
        return copy.deepcopy(self._data)

    def restore(self, snap) -> None:
        self._data = copy.deepcopy(snap)

    # ── access ──
    def key(self, slp: str | Path, track: int) -> Tuple[str, int]:
        return (_rel(slp, self.root), int(track))

    def resolve(self, slp_key: str) -> Path:
        p = Path(slp_key)
        return p if p.is_absolute() else self.root / p

    def _layer(self, key, layer) -> List[Segment]:
        return self._data.setdefault(key, {REGION: [], WALK: []}).setdefault(layer, [])

    def regions(self, slp: str | Path, track: int) -> List[Segment]:
        return self._data.get(self.key(slp, track), {}).get(REGION, [])

    def walks(self, slp: str | Path, track: int) -> List[Segment]:
        return self._data.get(self.key(slp, track), {}).get(WALK, [])

    def keys(self) -> List[Tuple[str, int]]:
        """(slp, track) pairs that have at least one training region."""
        return [k for k, v in self._data.items() if v.get(REGION)]

    def frame_labels(self, slp: str | Path, track: int, n_frames: int) -> np.ndarray:
        """int8 array: 1 = walk, 0 = not walking (in a region), -1 = not used."""
        y = np.full(n_frames, -1, dtype=np.int8)
        for s in self.regions(slp, track):
            y[max(s.start, 0):min(s.end, n_frames)] = 0
        for s in self.walks(slp, track):
            y[max(s.start, 0):min(s.end, n_frames)] = 1
        return y

    def counts(self, slp: str | Path | None = None, track: int | None = None) -> Dict[str, int]:
        """Frame counts: region, walk, not_walk. All flies unless slp/track given."""
        if slp is not None:
            keys = [self.key(slp, track)] if track is not None else \
                   [k for k in self._data if k[0] == _rel(slp, self.root)]
        else:
            keys = list(self._data)
        reg = sum(s.end - s.start for k in keys for s in self._data.get(k, {}).get(REGION, []))
        walk = sum(s.end - s.start for k in keys for s in self._data.get(k, {}).get(WALK, []))
        return {REGION: reg, WALK: walk, "not_walk": reg - walk}

    def region_at(self, slp, track, frame) -> Optional[Segment]:
        return _at(self.regions(slp, track), frame)

    def walk_at(self, slp, track, frame) -> Optional[Segment]:
        return _at(self.walks(slp, track), frame)

    # ── editing ──
    def _add_walk(self, key, start, end) -> None:
        self._data.setdefault(key, {REGION: [], WALK: []})
        self._data[key][WALK] = _add(self._layer(key, WALK), start, end)
        self._data[key][REGION] = _add(self._layer(key, REGION), start, end)

    def add_walk(self, slp, track, start: int, end: int) -> None:
        """Mark [start, end) as walking (also makes it part of a training region)."""
        if end > start:
            self._add_walk(self.key(slp, track), start, end)

    def remove_walk(self, slp, track, start: int, end: int) -> None:
        """Unmark walking in [start, end); the frames stay in their region as not-walking."""
        key = self.key(slp, track)
        self._data[key][WALK] = _remove(self._layer(key, WALK), start, end)

    def add_region(self, slp, track, start: int, end: int) -> None:
        """Add [start, end) to the training regions (unmarked frames = not walking)."""
        if end > start:
            key = self.key(slp, track)
            self._data[key][REGION] = _add(self._layer(key, REGION), start, end)

    def remove_region(self, slp, track, start: int, end: int) -> None:
        """Drop [start, end) from training entirely (walk marks there are removed too)."""
        key = self.key(slp, track)
        self._data[key][REGION] = _remove(self._layer(key, REGION), start, end)
        self._data[key][WALK] = _remove(self._layer(key, WALK), start, end)


def ranges_to_binary(ranges: Iterable, n_frames: int) -> np.ndarray:
    """(N, 2) [start, end) ranges -> boolean per-frame mask."""
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in ranges:
        mask[int(start):int(end)] = True
    return mask


def binary_to_ranges(mask: np.ndarray) -> np.ndarray:
    """Boolean per-frame mask -> (N, 2) int array of [start, end) ranges."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return np.column_stack([starts, ends]).astype(int) if len(starts) else np.zeros((0, 2), int)
