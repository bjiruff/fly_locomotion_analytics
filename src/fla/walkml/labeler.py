"""Video labelling GUI for forward-walking bouts: ``fla-walk-label``.

Layout
------
* Video (top)           -- current frame, with the SLEAP skeleton drawn on.
                            Selected fly in orange, the other fly in grey.
* Speed plot (middle)   -- thorax speed (mm/s, from Gaussian-smoothed thorax
                            positions) for a window around the current frame.
                            Dashed line = the heuristic's 2 mm/s threshold.
                            Background shading = your labels; strips along the
                            top = heuristic bouts (blue) and model bouts (purple).
* Overview (bottom)     -- the whole recording: labels / heuristic / model.

Labelling
---------
1. Press R at the start and R at the end of a stretch you want to train on
   (a *training region*). All of it is now "not walking" (red).
2. Inside it, press W ... W around each forward-walking bout (green).
Frames outside training regions are not used for training at all.

Click or drag on the speed plot or overview to seek. Scroll on the speed plot
to zoom its time window. Press ? for keyboard shortcuts.

Labels autosave to labels/walking_labels.csv after every change.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from ..constants import FPS, PX_PER_MM
from ..locomotion import get_frames_when_walking_forward
from .features import _smooth
from .labels import WALK, LabelStore, _remove, find_project_root, ranges_to_binary

HEURISTIC_THRESHOLD_MM_S = 2.0   # matches get_frames_when_walking_forward(units="mm")

C_WALK = QColor(46, 160, 67)
C_NOTWALK = QColor(214, 69, 65)
C_REGION_EDGE = QColor(60, 60, 60)
C_HEUR = QColor(52, 120, 220)
C_MODEL = QColor(150, 80, 200)
C_PENDING = QColor(240, 180, 0)

SHORTCUTS = """\
<b>Labelling</b><br>
Press a key once to start a range and again to finish it (the range
includes the current frame).<br><br>
R &nbsp; add a <b>training region</b>: everything in it counts as
<span style='color:#d64541'><b>not walking</b></span> unless you mark it as walking<br>
W &nbsp; mark <span style='color:#2ea043'><b>walking forward</b></span>
(also adds it to a training region)<br>
E &nbsp; un-mark walking (frames go back to not walking)<br>
X &nbsp; remove from training regions (frames are no longer used)<br>
Delete / Backspace &nbsp; un-mark the walking bout under the cursor<br>
Shift+Delete &nbsp; remove the whole training region under the cursor<br>
Esc &nbsp; cancel the range you started<br>
Cmd/Ctrl+Z &nbsp; undo<br><br>
<b>Navigation</b><br>
Space &nbsp; play / pause<br>
← / → &nbsp; 1 frame &nbsp;&nbsp; Shift+← / → &nbsp; 10 frames<br>
↑ / ↓ &nbsp; 1 second<br>
H / Shift+H &nbsp; next / previous heuristic bout<br>
N / Shift+N &nbsp; next / previous training region<br>
U &nbsp; next frame outside training regions where the model is unsure (needs a model)<br>
Tab &nbsp; switch fly<br>
- / = &nbsp; slower / faster playback<br><br>
<b>View</b><br>
Z &nbsp; zoom video on the selected fly<br>
S &nbsp; toggle skeleton<br>
F &nbsp; toggle forward-velocity line in the speed plot<br>
Scroll on the speed plot &nbsp; zoom its time window
"""


# ── data ───────────────────────────────────────────────────────────────────────

class VideoReader:
    """Random-access frame reader that stays sequential during playback."""

    def __init__(self, path: Path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise IOError(f"Could not open video {path}")
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._next = 0
        self._last_idx = -1
        self._last = None

    def get(self, i: int) -> Optional[np.ndarray]:
        if i == self._last_idx:
            return self._last
        if not (0 <= i - self._next <= 30):     # short forward hops: decode through
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self._next = i
        while self._next < i:
            self.cap.grab()
            self._next += 1
        ok, frame = self.cap.read()
        self._next += 1
        if not ok:
            return None
        self._last_idx, self._last = i, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self._last


class FlyData:
    """Everything the GUI needs about one fly (computed once per fly)."""

    def __init__(self, fly: dict, n_frames: int):
        self.fly = fly
        self.n = n_frames
        self.heuristic = ranges_to_binary(get_frames_when_walking_forward(fly), n_frames)
        self.model_prob: Optional[np.ndarray] = None
        self.model_mask: Optional[np.ndarray] = None
        self._speed_sigma = None
        self.speed = self.fwd = None

    def speeds(self, sigma: float):
        """Thorax speed and forward velocity (mm/s) from Gaussian-smoothed positions."""
        if sigma != self._speed_sigma:
            th = _smooth(self.fly["thorax1"].astype(float), sigma) if sigma > 0 else self.fly["thorax1"]
            hd = _smooth(self.fly["head1"].astype(float), sigma) if sigma > 0 else self.fly["head1"]
            v = np.vstack([[np.nan, np.nan], np.diff(th, axis=0)]) * FPS / PX_PER_MM
            h = hd - th
            with np.errstate(invalid="ignore", divide="ignore"):
                h = h / np.linalg.norm(h, axis=1, keepdims=True)
            self.speed = np.linalg.norm(v, axis=1)
            self.fwd = np.sum(v * h, axis=1)
            self._speed_sigma = sigma
        return self.speed, self.fwd


# ── widgets ────────────────────────────────────────────────────────────────────

class VideoView(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#111; color:#aaa;")
        self.setText("Choose a .slp file above")
        self._buf = None

    def show_rgb(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        scale = min(self.width() / w, self.height() / h)
        tw, th = max(1, int(w * scale)), max(1, int(h * scale))
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._buf = np.ascontiguousarray(img)
        qimg = QImage(self._buf.data, tw, th, 3 * tw, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(qimg))


class _TimelineBase(QWidget):
    seek = Signal(int)

    def __init__(self, app: "LabelerWindow"):
        super().__init__()
        self.app = app
        self.setMouseTracking(False)

    def frame_range(self):
        raise NotImplementedError

    def plot_rect(self) -> QRectF:
        raise NotImplementedError

    def x_of(self, f: float) -> float:
        f0, f1 = self.frame_range()
        r = self.plot_rect()
        return r.left() + (f - f0) / max(f1 - f0, 1) * r.width()

    def f_of(self, x: float) -> int:
        f0, f1 = self.frame_range()
        r = self.plot_rect()
        return int(round(f0 + (x - r.left()) / max(r.width(), 1) * (f1 - f0)))

    def mousePressEvent(self, e):
        self.seek.emit(self.f_of(e.position().x()))

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.seek.emit(self.f_of(e.position().x()))

    def _fill_mask(self, p: QPainter, mask: np.ndarray, f0: int, f1: int,
                   y: float, h: float, color: QColor) -> None:
        """Draw True runs of mask[f0:f1] as rectangles."""
        seg = mask[max(f0, 0):max(min(f1, len(mask)), 0)]
        if not len(seg):
            return
        m = np.concatenate([[False], seg, [False]]).astype(np.int8)
        d = np.diff(m)
        off = max(f0, 0)
        for s, e in zip(np.where(d == 1)[0] + off, np.where(d == -1)[0] + off):
            x0, x1 = self.x_of(s), self.x_of(e)
            p.fillRect(QRectF(x0, y, max(x1 - x0, 1.0), h), color)

    def _draw_labels(self, p: QPainter, f0: int, f1: int, y: float, h: float, alpha: int,
                     edges: bool = False) -> None:
        """Training regions in red (= not walking), walk ranges in green on top."""
        regions, walks = self.app.current_labels()
        not_walk = regions
        for w in walks:                       # regions minus walks
            not_walk = _remove(not_walk, w.start, w.end)
        for segs, color in ((not_walk, C_NOTWALK), (walks, C_WALK)):
            c = QColor(color)
            c.setAlpha(alpha)
            for s in segs:
                if s.end < f0 or s.start > f1:
                    continue
                x0, x1 = self.x_of(s.start), self.x_of(s.end)
                p.fillRect(QRectF(x0, y, max(x1 - x0, 1.0), h), c)
        if edges:   # solid lines at region boundaries
            p.setPen(QPen(C_REGION_EDGE, 1.5))
            for s in regions:
                for f in (s.start, s.end):
                    if f0 <= f <= f1:
                        p.drawLine(QPointF(self.x_of(f), y), QPointF(self.x_of(f), y + h))
        pend = self.app.pending
        if pend is not None:
            a, b = sorted((pend[0], self.app.frame))
            c = QColor(C_PENDING)
            c.setAlpha(alpha)
            p.fillRect(QRectF(self.x_of(a), y, max(self.x_of(b + 1) - self.x_of(a), 1.0), h), c)


class SpeedPlot(_TimelineBase):
    """Thorax speed around the current frame, with labels and bouts overlaid."""

    LEFT, RIGHT, TOP, BOTTOM = 48, 10, 22, 20

    def __init__(self, app):
        super().__init__(app)
        self.window_s = 6.0
        self.show_fwd = False
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def frame_range(self):
        half = self.window_s * FPS / 2
        return self.app.frame - half, self.app.frame + half

    def plot_rect(self) -> QRectF:
        return QRectF(self.LEFT, self.TOP, self.width() - self.LEFT - self.RIGHT,
                      self.height() - self.TOP - self.BOTTOM)

    def wheelEvent(self, e):
        factor = 1.25 if e.angleDelta().y() < 0 else 0.8
        self.window_s = float(np.clip(self.window_s * factor, 1.0, 120.0))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(250, 250, 250))
        fd = self.app.flydata
        if fd is None:
            return
        r = self.plot_rect()
        f0, f1 = self.frame_range()
        i0, i1 = int(np.floor(f0)), int(np.ceil(f1)) + 1
        p.setFont(QFont("Helvetica", 9))

        # labels as background shading
        self._draw_labels(p, i0, i1, r.top(), r.height(), 60, edges=True)

        # heuristic / model strips above the plot
        p.setPen(QColor(90, 90, 90))
        p.drawText(QRectF(0, 2, self.LEFT - 4, 9), Qt.AlignRight | Qt.AlignVCenter, "heur")
        p.drawText(QRectF(0, 11, self.LEFT - 4, 9), Qt.AlignRight | Qt.AlignVCenter, "model")
        self._fill_mask(p, fd.heuristic, i0, i1, 2, 8, C_HEUR)
        if fd.model_mask is not None:
            self._fill_mask(p, fd.model_mask, i0, i1, 12, 8, C_MODEL)

        speed, fwd = fd.speeds(self.app.sigma_spin.value())
        a, b = max(i0, 0), min(i1, fd.n)
        seg = speed[a:b]
        finite = seg[np.isfinite(seg)]
        ymax = max(5.0, float(np.percentile(finite, 99)) * 1.15) if len(finite) else 5.0
        ymin = 0.0
        if self.show_fwd:
            fseg = fwd[a:b][np.isfinite(fwd[a:b])]
            if len(fseg) and fseg.min() < 0:
                ymin = min(0.0, float(fseg.min()) * 1.15)

        def y_of(v):
            return r.bottom() - (v - ymin) / (ymax - ymin) * r.height()

        # y grid + ticks
        step = _nice_step((ymax - ymin) / 4)
        p.setPen(QPen(QColor(225, 225, 225), 1))
        v = np.ceil(ymin / step) * step
        while v <= ymax:
            y = y_of(v)
            p.setPen(QPen(QColor(225, 225, 225), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(90, 90, 90))
            p.drawText(QRectF(0, y - 6, self.LEFT - 6, 12), Qt.AlignRight | Qt.AlignVCenter, f"{v:g}")
            v += step
        p.save()
        p.translate(10, r.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-40, -8, 80, 12), Qt.AlignCenter, "mm/s")
        p.restore()

        # x ticks (frames)
        xstep = _nice_step((f1 - f0) / 6)
        f = np.ceil(f0 / xstep) * xstep
        while f <= f1:
            x = self.x_of(f)
            p.setPen(QPen(QColor(235, 235, 235), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(QColor(90, 90, 90))
            p.drawText(QRectF(x - 40, r.bottom() + 2, 80, 14), Qt.AlignCenter, f"{int(f)}")
            f += xstep

        # heuristic threshold
        p.setPen(QPen(C_HEUR, 1, Qt.DashLine))
        yt = y_of(HEURISTIC_THRESHOLD_MM_S)
        p.drawLine(QPointF(r.left(), yt), QPointF(r.right(), yt))
        if ymin < 0:
            p.setPen(QPen(QColor(160, 160, 160), 1))
            p.drawLine(QPointF(r.left(), y_of(0)), QPointF(r.right(), y_of(0)))

        p.setClipRect(r)
        if self.show_fwd:
            p.setPen(QPen(QColor(230, 120, 30), 1.2))
            p.drawPath(self._trace(fwd, a, b, y_of))
        p.setPen(QPen(QColor(30, 30, 30), 1.6))
        p.drawPath(self._trace(speed, a, b, y_of))
        p.setClipping(False)

        # cursor
        xc = self.x_of(self.app.frame)
        p.setPen(QPen(QColor(220, 0, 0), 1.5))
        p.drawLine(QPointF(xc, r.top() - 20), QPointF(xc, r.bottom()))
        if 0 <= self.app.frame < fd.n and np.isfinite(speed[self.app.frame]):
            txt = f"{speed[self.app.frame]:.1f} mm/s"
            if self.show_fwd:
                txt += f"  (fwd {fwd[self.app.frame]:+.1f})"
            p.setPen(QColor(200, 0, 0))
            p.drawText(QRectF(xc + 4, r.top() + 2, 200, 12), Qt.AlignLeft, txt)
        p.setPen(QColor(200, 200, 200))
        p.drawRect(r)

    def _trace(self, arr, a, b, y_of) -> QPainterPath:
        path = QPainterPath()
        pen_down = False
        for i in range(a, b):
            v = arr[i]
            if not np.isfinite(v):
                pen_down = False
                continue
            pt = QPointF(self.x_of(i), y_of(v))
            if pen_down:
                path.lineTo(pt)
            else:
                path.moveTo(pt)
                pen_down = True
        return path


class Overview(_TimelineBase):
    """Whole-recording timeline: labels / heuristic / model lanes."""

    LEFT, RIGHT = 48, 10

    def __init__(self, app):
        super().__init__(app)
        self.setFixedHeight(46)

    def frame_range(self):
        return 0, max(self.app.n_frames, 1)

    def plot_rect(self) -> QRectF:
        return QRectF(self.LEFT, 2, self.width() - self.LEFT - self.RIGHT, self.height() - 4)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(245, 245, 245))
        fd = self.app.flydata
        if fd is None:
            return
        r = self.plot_rect()
        lane = r.height() / 3
        p.setFont(QFont("Helvetica", 9))
        for k, name in enumerate(("labels", "heur", "model")):
            p.setPen(QColor(90, 90, 90))
            p.drawText(QRectF(0, r.top() + k * lane, self.LEFT - 4, lane),
                       Qt.AlignRight | Qt.AlignVCenter, name)
        n = fd.n
        self._draw_labels(p, 0, n, r.top(), lane - 1, 255)
        self._fill_mask(p, fd.heuristic, 0, n, r.top() + lane, lane - 1, C_HEUR)
        if fd.model_mask is not None:
            self._fill_mask(p, fd.model_mask, 0, n, r.top() + 2 * lane, lane - 1, C_MODEL)
        # visible speed-plot window
        w0, w1 = self.app.speed_plot.frame_range()
        p.setPen(QPen(QColor(0, 0, 0, 120), 1))
        p.drawRect(QRectF(self.x_of(w0), r.top(), max(self.x_of(w1) - self.x_of(w0), 2), r.height()))
        p.setPen(QPen(QColor(220, 0, 0), 1.5))
        xc = self.x_of(self.app.frame)
        p.drawLine(QPointF(xc, r.top()), QPointF(xc, r.bottom()))


def _nice_step(raw: float) -> float:
    if raw <= 0 or not np.isfinite(raw):
        return 1.0
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


# ── main window ────────────────────────────────────────────────────────────────

class LabelerWindow(QMainWindow):
    SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]

    def __init__(self, labels_path=None, slp_dir=None, video_dir=None, model_path=None):
        super().__init__()
        self.root = find_project_root()
        self.store = LabelStore(labels_path)
        self.slp_dir = Path(slp_dir) if slp_dir else self.root / "slps"
        self.video_dir = Path(video_dir) if video_dir else self.root / "videos"
        self.model_path = Path(model_path) if model_path else self.root / "models" / "walk_model.joblib"
        self.model = None

        self.slp_path: Optional[Path] = None
        self.reader: Optional[VideoReader] = None
        self.labels = None
        self.trx: Optional[np.ndarray] = None       # (frames, tracks, nodes, 2)
        self.edges: List = []
        self.flies: Dict[int, FlyData] = {}
        self.track = 0
        self.frame = 0
        self.n_frames = 0
        self.pending = None                          # (start_frame, label | "erase")
        self.undo_stack: List = []
        self.zoom = False
        self.show_skeleton = True
        self.speed_idx = 3

        self.play_timer = QTimer(self)
        self.play_timer.setInterval(15)
        self.play_timer.timeout.connect(self._tick)
        self.play_clock = QElapsedTimer()
        self.play_start_frame = 0

        self._build_ui()
        self._load_model(quiet=True)
        self.setWindowTitle("Forward-walking labeller")
        self.resize(1100, 1000)

    # ── ui ──
    def _build_ui(self):
        top = QHBoxLayout()
        self.slp_combo = QComboBox()
        self.slp_combo.setMinimumWidth(260)
        self._populate_slps()
        self.slp_combo.currentIndexChanged.connect(self._on_slp_chosen)
        browse = QPushButton("Open…")
        browse.clicked.connect(self._browse_slp)
        self.fly_combo = QComboBox()
        self.fly_combo.currentIndexChanged.connect(self._on_fly_chosen)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.0, 10.0)
        self.sigma_spin.setSingleStep(0.5)
        self.sigma_spin.setValue(1.0)
        self.sigma_spin.setPrefix("smoothing σ ")
        self.sigma_spin.setSuffix(" fr")
        self.sigma_spin.setToolTip("Gaussian smoothing (frames) applied to thorax positions before computing speed")
        self.sigma_spin.valueChanged.connect(lambda _: self.speed_plot.update())
        self.fwd_check = QCheckBox("forward vel.")
        self.fwd_check.setToolTip("Also plot velocity along the body axis (negative = walking backwards)")
        self.fwd_check.toggled.connect(self._toggle_fwd)
        model_btn = QPushButton("Reload model")
        model_btn.clicked.connect(lambda: self._load_model(quiet=False))
        help_btn = QPushButton("Shortcuts (?)")
        help_btn.clicked.connect(self._show_help)

        for w in (QLabel("Video:"), self.slp_combo, browse, QLabel("Fly:"), self.fly_combo,
                  self.sigma_spin, self.fwd_check, model_btn, help_btn):
            top.addWidget(w)
            w.setFocusPolicy(Qt.NoFocus)
        top.addStretch()

        self.video = VideoView()
        self.speed_plot = SpeedPlot(self)
        self.speed_plot.seek.connect(self.set_frame)
        self.overview = Overview(self)
        self.overview.seek.connect(self.set_frame)

        legend = QLabel(
            "<span style='color:#d64541'>■</span> training region (not walking) &nbsp; "
            "<span style='color:#2ea043'>■</span> walking &nbsp; "
            "<span style='color:#f0b400'>■</span> range in progress &nbsp; "
            "<span style='color:#3478dc'>■</span> heuristic (– – 2 mm/s) &nbsp; "
            "<span style='color:#9650c8'>■</span> model<br>"
            "<b>R</b> training region · <b>W</b> walking · <b>E</b> un-mark walking · "
            "<b>X</b> remove region · <b>Space</b> play · <b>?</b> all keys")
        legend.setStyleSheet("color:#444;")

        lay = QVBoxLayout()
        lay.addLayout(top)
        lay.addWidget(self.video, stretch=1)
        lay.addWidget(self.speed_plot)
        lay.addWidget(self.overview)
        lay.addWidget(legend)
        central = QWidget()
        central.setLayout(lay)
        central.setFocusPolicy(Qt.StrongFocus)
        self.setCentralWidget(central)
        central.setFocus()
        self.status = self.statusBar()

    def _populate_slps(self):
        self.slp_combo.blockSignals(True)
        self.slp_combo.clear()
        self.slp_combo.addItem("— choose a .slp —", None)
        if self.slp_dir.exists():
            for p in sorted(self.slp_dir.rglob("*.slp")):
                if "predictions" in p.parts:
                    continue
                n = self.store.counts(p)["region"]
                tag = f"   [{n:,} frames in training regions]" if n else ""
                self.slp_combo.addItem(f"{p.relative_to(self.slp_dir)}{tag}", str(p.resolve()))
        self.slp_combo.blockSignals(False)

    def _show_help(self):
        QMessageBox.information(self, "Keyboard shortcuts", SHORTCUTS)

    def _toggle_fwd(self, on: bool):
        self.speed_plot.show_fwd = on
        self.speed_plot.update()

    # ── loading ──
    def _browse_slp(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open SLEAP file", str(self.slp_dir), "SLEAP (*.slp)")
        if path:
            self.open_slp(Path(path))

    def _on_slp_chosen(self, idx: int):
        path = self.slp_combo.itemData(idx)
        if path:
            self.open_slp(Path(path))

    def _resolve_video(self, labels) -> Optional[Path]:
        fn = Path(labels.videos[0].filename) if labels.videos else None
        candidates = []
        if fn is not None:
            candidates += [fn, self.video_dir / fn.name]
        candidates += sorted(self.video_dir.glob(f"{self.slp_path.stem}*.mp4"))
        for c in candidates:
            if c.exists():
                return c
        path, _ = QFileDialog.getOpenFileName(
            self, f"Find the video for {self.slp_path.name}", str(self.video_dir), "Video (*.mp4 *.avi *.mov)")
        return Path(path) if path else None

    def open_slp(self, path: Path):
        import sleap_io as sio
        from ..kinematics import get_bodypart_coords
        self.pause()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.status.showMessage(f"Loading {path.name} …")
            QApplication.processEvents()
            labels = sio.load_slp(str(path), open_videos=False)
            self.slp_path = path
            video = self._resolve_video(labels)
            if video is None:
                return
            self.reader = VideoReader(video)
            trx = labels.numpy(video=None)
            valid = ~np.all(np.isnan(trx), axis=(0, 2, 3))
            self.trx = trx[:, valid]
            self.labels = labels
            try:
                self.edges = list(labels.skeleton.edge_inds)
            except Exception:
                self.edges = []
            self.n_frames = min(self.reader.n_frames, len(self.trx))
            self.flies = {}
            for t in range(self.trx.shape[1]):
                self.flies[t] = FlyData(get_bodypart_coords(labels, t, smoothing=False), self.n_frames)
            self.fly_combo.blockSignals(True)
            self.fly_combo.clear()
            for t in self.flies:
                self.fly_combo.addItem(f"fly {t}", t)
            self.fly_combo.blockSignals(False)
            self.track = 0
            self.pending = None
            self.undo_stack.clear()
            self._predict_current()
            i = self.slp_combo.findData(str(path.resolve()))
            if i >= 0 and i != self.slp_combo.currentIndex():
                self.slp_combo.blockSignals(True)
                self.slp_combo.setCurrentIndex(i)
                self.slp_combo.blockSignals(False)
            self.setWindowTitle(f"Forward-walking labeller — {path.name}  ({video.name})")
            self.set_frame(0)
        except Exception as e:  # show, don't crash the GUI
            QMessageBox.critical(self, "Could not open file", f"{type(e).__name__}: {e}")
        finally:
            QApplication.restoreOverrideCursor()

    def _on_fly_chosen(self, idx: int):
        t = self.fly_combo.itemData(idx)
        if t is None:
            return
        self.track = t
        self.pending = None
        self._predict_current()
        self.refresh()

    def _load_model(self, quiet: bool):
        from .model import load_model
        try:
            self.model = load_model(self.model_path)
            for fd in self.flies.values():
                fd.model_prob = fd.model_mask = None
            self._predict_current()
            if not quiet:
                self.status.showMessage(f"Loaded model from {self.model_path}", 5000)
        except Exception as e:
            self.model = None
            if not quiet:
                QMessageBox.warning(self, "No model", str(e))
        self.refresh()

    def _predict_current(self):
        fd = self.flydata
        if fd is None or self.model is None or fd.model_prob is not None:
            return
        from .model import _valid_frames, postprocess, predict_walking_proba
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            fd.model_prob = predict_walking_proba(fd.fly, self.model)[: fd.n]
            fd.model_mask = postprocess(fd.model_prob, _valid_frames(fd.fly)[: fd.n],
                                        **self.model["postprocess"])
        except Exception as e:
            self.status.showMessage(f"Model prediction failed: {e}", 8000)
        finally:
            QApplication.restoreOverrideCursor()

    # ── state helpers ──
    @property
    def flydata(self) -> Optional[FlyData]:
        return self.flies.get(self.track)

    def current_labels(self):
        """(regions, walks) segment lists for the current fly."""
        if self.slp_path is None:
            return [], []
        return (self.store.regions(self.slp_path, self.track),
                self.store.walks(self.slp_path, self.track))

    def set_frame(self, f: int):
        if self.reader is None:
            return
        self.frame = int(np.clip(f, 0, self.n_frames - 1))
        self.refresh()

    # ── drawing ──
    def refresh(self):
        if self.reader is None:
            return
        img = self.reader.get(self.frame)
        if img is not None:
            img = img.copy()
            if self.show_skeleton:
                self._draw_skeletons(img)
            if self.zoom:
                img = self._crop_on_fly(img)
            self.video.show_rgb(img)
        self.speed_plot.update()
        self.overview.update()
        self._update_status()

    def _draw_skeletons(self, img: np.ndarray):
        pts_all = self.trx[self.frame]
        for t in range(pts_all.shape[0]):
            sel = t == self.track
            color = (255, 140, 0) if sel else (160, 160, 160)
            pts = pts_all[t]
            for a, b in self.edges:
                if np.isfinite(pts[[a, b]]).all():
                    cv2.line(img, tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int)),
                             color, 1, cv2.LINE_AA)
            for pt in pts:
                if np.isfinite(pt).all():
                    cv2.circle(img, tuple(np.round(pt).astype(int)), 3 if sel else 2, color, -1, cv2.LINE_AA)

    def _crop_on_fly(self, img: np.ndarray) -> np.ndarray:
        fd = self.flydata
        th = fd.fly["thorax1"]
        c = th[self.frame]
        if not np.isfinite(c).all():
            ok = np.where(np.isfinite(th[: self.frame + 1]).all(axis=1))[0]
            if not len(ok):
                return img
            c = th[ok[-1]]
        half = int(max(fd.fly["body_length"] * 2.5, 80))
        h, w = img.shape[:2]
        cx = int(np.clip(c[0], half, w - half))
        cy = int(np.clip(c[1], half, h - half))
        return img[max(cy - half, 0): cy + half, max(cx - half, 0): cx + half]

    def _update_status(self):
        lab = "—"
        if self.slp_path is not None:
            if self.store.walk_at(self.slp_path, self.track, self.frame):
                lab = "WALKING"
            elif self.store.region_at(self.slp_path, self.track, self.frame):
                lab = "not walking"
            else:
                lab = "not in a training region"
        fd = self.flydata
        extra = ""
        if fd is not None and fd.model_prob is not None:
            extra = f"   model p(walk) = {fd.model_prob[self.frame]:.2f}"
        pend = ""
        if self.pending:
            pend = f"   ● {self.PENDING_NAMES[self.pending[1]]} from frame {self.pending[0]}"
        c = self.store.counts()
        self.status.showMessage(
            f"frame {self.frame} / {self.n_frames - 1}   t = {self.frame / FPS:7.2f} s   "
            f"label: {lab}{extra}{pend}   |   speed ×{self.SPEEDS[self.speed_idx]:g}   |   "
            f"all flies: {c['region']:,} training frames ({c[WALK]:,} walk, {c['not_walk']:,} not)")

    # ── playback ──
    def play(self):
        if self.reader is None:
            return
        self.play_start_frame = self.frame
        self.play_clock.restart()
        self.play_timer.start()

    def pause(self):
        self.play_timer.stop()

    def _tick(self):
        target = self.play_start_frame + int(self.play_clock.elapsed() / 1000 * FPS * self.SPEEDS[self.speed_idx])
        if target >= self.n_frames - 1:
            self.pause()
            target = self.n_frames - 1
        if target != self.frame:
            self.set_frame(target)

    def _change_speed(self, d: int):
        was = self.play_timer.isActive()
        self.pause()
        self.speed_idx = int(np.clip(self.speed_idx + d, 0, len(self.SPEEDS) - 1))
        if was:
            self.play()
        self._update_status()

    # ── labelling ──
    PENDING_NAMES = {"region": "training region", "walk": "walk range",
                     "unwalk": "un-mark walking", "unregion": "remove from training"}

    def _snapshot(self):
        self.undo_stack.append(self.store.snapshot())
        del self.undo_stack[:-100]

    def _undo(self):
        if not self.undo_stack:
            return
        self.store.restore(self.undo_stack.pop())
        self.store.save()
        self.refresh()

    def _apply(self, kind: str, a: int, b: int):
        """Apply a label operation to frames [a, b)."""
        st, slp, t = self.store, self.slp_path, self.track
        self._snapshot()
        {"region": st.add_region, "walk": st.add_walk,
         "unwalk": st.remove_walk, "unregion": st.remove_region}[kind](slp, t, a, b)
        st.save()
        self.refresh()

    def _mark(self, kind: str):
        if self.slp_path is None:
            return
        if self.pending is None or self.pending[1] != kind:
            self.pending = (self.frame, kind)
            self.refresh()
            return
        a, b = sorted((self.pending[0], self.frame))
        self.pending = None
        self._apply(kind, a, b + 1)

    def _delete_here(self, whole_region: bool):
        if self.slp_path is None:
            return
        if whole_region:
            seg = self.store.region_at(self.slp_path, self.track, self.frame)
            if seg:
                self._apply("unregion", seg.start, seg.end)
        else:
            seg = self.store.walk_at(self.slp_path, self.track, self.frame)
            if seg:
                self._apply("unwalk", seg.start, seg.end)

    def _jump_region(self, forward: bool):
        regions, _ = self.current_labels()
        starts = np.array([s.start for s in regions])
        cand = starts[starts > self.frame] if forward else starts[starts < self.frame]
        if len(cand):
            self.set_frame(cand[0] if forward else cand[-1])

    def _jump_heuristic(self, forward: bool):
        fd = self.flydata
        if fd is None:
            return
        starts = np.where(np.diff(fd.heuristic.astype(np.int8), prepend=0) == 1)[0]
        cand = starts[starts > self.frame] if forward else starts[starts < self.frame]
        if len(cand):
            self.set_frame(cand[0] if forward else cand[-1])

    def _jump_uncertain(self):
        fd = self.flydata
        if fd is None or fd.model_prob is None:
            self.status.showMessage("No model loaded — train one with `fla-walk-train` first.", 5000)
            return
        unl = self.store.frame_labels(self.slp_path, self.track, fd.n) < 0
        unsure = (fd.model_prob > 0.25) & (fd.model_prob < 0.75) & unl
        idx = np.where(unsure[self.frame + 1:])[0]
        if len(idx):
            self.set_frame(self.frame + 1 + idx[0])
        else:
            self.status.showMessage("No more uncertain frames outside training regions after this point.", 5000)

    # ── keyboard ──
    def keyPressEvent(self, e):
        k, mod = e.key(), e.modifiers()
        shift = bool(mod & Qt.ShiftModifier)
        if k == Qt.Key_Z and mod & Qt.ControlModifier:   # Cmd+Z on macOS
            self._undo()
        elif k == Qt.Key_Space:
            self.pause() if self.play_timer.isActive() else self.play()
        elif k == Qt.Key_Right:
            self.pause(); self.set_frame(self.frame + (10 if shift else 1))
        elif k == Qt.Key_Left:
            self.pause(); self.set_frame(self.frame - (10 if shift else 1))
        elif k == Qt.Key_Up:
            self.pause(); self.set_frame(self.frame + FPS)
        elif k == Qt.Key_Down:
            self.pause(); self.set_frame(self.frame - FPS)
        elif k == Qt.Key_Home:
            self.set_frame(0)
        elif k == Qt.Key_End:
            self.set_frame(self.n_frames - 1)
        elif k == Qt.Key_R:
            self._mark("region")
        elif k == Qt.Key_W:
            self._mark("walk")
        elif k == Qt.Key_E:
            self._mark("unwalk")
        elif k == Qt.Key_X:
            self._mark("unregion")
        elif k == Qt.Key_Escape:
            self.pending = None; self.refresh()
        elif k in (Qt.Key_Delete, Qt.Key_Backspace):
            self._delete_here(whole_region=shift)
        elif k == Qt.Key_N:
            self.pause(); self._jump_region(forward=not shift)
        elif k == Qt.Key_H:
            self.pause(); self._jump_heuristic(forward=not shift)
        elif k == Qt.Key_U:
            self.pause(); self._jump_uncertain()
        elif k in (Qt.Key_Tab, Qt.Key_Backtab):
            if self.fly_combo.count():
                self.fly_combo.setCurrentIndex((self.fly_combo.currentIndex() + 1) % self.fly_combo.count())
        elif k in (Qt.Key_Minus, Qt.Key_Underscore):
            self._change_speed(-1)
        elif k in (Qt.Key_Equal, Qt.Key_Plus):
            self._change_speed(+1)
        elif k == Qt.Key_Z:
            self.zoom = not self.zoom; self.refresh()
        elif k == Qt.Key_S:
            self.show_skeleton = not self.show_skeleton; self.refresh()
        elif k == Qt.Key_F:
            self.fwd_check.toggle()
        elif k == Qt.Key_Question or (k == Qt.Key_Slash and shift):
            self._show_help()
        else:
            super().keyPressEvent(e)

    def focusNextPrevChild(self, nxt):   # keep Tab for switching flies
        return False

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.refresh()

    def closeEvent(self, e):
        self.pause()
        self.store.save()
        super().closeEvent(e)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Label forward-walking bouts in fly videos.")
    ap.add_argument("slp", nargs="?", help=".slp file to open straight away")
    ap.add_argument("--labels", help="labels CSV (default labels/walking_labels.csv)")
    ap.add_argument("--slp-dir", help="folder searched for .slp files (default slps/)")
    ap.add_argument("--video-dir", help="folder with the videos (default videos/)")
    ap.add_argument("--model", help="trained model (default models/walk_model.joblib)")
    args = ap.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = LabelerWindow(args.labels, args.slp_dir, args.video_dir, args.model)
    win.show()
    if args.slp:
        win.open_slp(Path(args.slp))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
