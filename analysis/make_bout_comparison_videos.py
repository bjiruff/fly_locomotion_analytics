"""Render videos with a timeline comparing heuristic and model walking bouts.

The original video frames are kept unscaled; a panel is added underneath with

* a scrolling +-10 s window: thorax speed (with the heuristic's 2 mm/s
  threshold) and one lane each for heuristic and model bouts, and
* the full recording: the same two lanes with a playhead.

Bout settings match analysis.ipynb (model min_bout=20; heuristic frame_req=20,
sigma=1, max_gap=1). Output: videos/<ID>_walking_bouts_timeline.mp4

Usage:
    poetry run python analysis/make_bout_comparison_videos.py IM081 IM086 ...
    poetry run python analysis/make_bout_comparison_videos.py IM081 --start 6000 --frames 900   # test clip
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

import cv2
import imageio_ffmpeg
import numpy as np
import sleap_io as sio

from fla import detect_walking_bouts, get_bodypart_coords, load_model
from fla.constants import FPS, PX_PER_MM
from fla.locomotion import _thorax_displacements

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(ROOT, "videos")

MODEL_PARAMS = {"min_bout": 20}
HEURISTIC_PARAMS = {"frame_req": 20, "units": "mm", "sigma": 1, "max_gap": 1}

# Layout (pixels)
PANEL_H = 276
LABEL_W = 210            # left column for lane labels
MARGIN_R = 20
WINDOW_S = 10            # half-width of the scrolling window (s)
SPEED_MAX = 20.0         # mm/s at the top of the speed trace
SPEED_THRESH = 2.0       # heuristic speed threshold (mm/s)

# Colors (BGR). Okabe-Ito blue / orange are distinguishable with color-vision deficiency.
BG = (28, 28, 28)
LANE_BG = (55, 55, 55)
TEXT = (235, 235, 235)
DIM = (150, 150, 150)
HEUR = (178, 114, 0)     # blue
MODEL = (0, 159, 230)    # orange
SPEED = (200, 200, 200)
PLAYHEAD = (255, 255, 255)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def find_slp(video_id: str) -> str:
    hits = glob.glob(os.path.join(ROOT, "slps", "*", f"{video_id}.slp"))
    if len(hits) != 1:
        sys.exit(f"Expected one .slp for {video_id}, found {hits}")
    return hits[0]


def bouts_to_mask(bouts: np.ndarray, n: int) -> np.ndarray:
    mask = np.zeros(n, bool)
    for s, e in bouts:
        mask[int(s):int(e)] = True
    return mask


def text(img, s, org, scale=0.55, color=TEXT, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def fmt_time(frame: int) -> str:
    t = frame / FPS
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


class Panel:
    def __init__(self, width: int, n_frames: int, heur: np.ndarray, model: np.ndarray,
                 speed: np.ndarray, video_id: str, group: str):
        self.w, self.n = width, n_frames
        self.heur, self.model, self.speed = heur, model, speed
        self.x0, self.x1 = LABEL_W, width - MARGIN_R
        self.plot_w = self.x1 - self.x0
        half = int(WINDOW_S * FPS)
        # frame offset (relative to the current frame) shown at each pixel column
        self.offsets = np.round(np.linspace(-half, half, self.plot_w)).astype(int)
        self.half = half

        # vertical layout
        self.y_title = 24
        self.sp_top, self.sp_h = 40, 54           # speed trace
        self.lh_top, self.lm_top, self.lane_h = 100, 132, 26   # zoom lanes
        self.ticks_y = 182
        self.ov_label_y = 212
        self.oh_top, self.om_top, self.ov_h = 220, 240, 14     # overview lanes

        self.bg = self._static(video_id, group)

    def _static(self, video_id, group):
        img = np.full((PANEL_H, self.w, 3), BG, np.uint8)
        text(img, f"{video_id}  ({group})", (12, self.y_title), 0.6)
        lx = 420
        cv2.rectangle(img, (lx, 12), (lx + 18, 26), HEUR, -1)
        text(img, "Rule-based heuristic", (lx + 26, self.y_title), 0.55)
        cv2.rectangle(img, (lx + 250, 12), (lx + 268, 26), MODEL, -1)
        text(img, "ML model (boosted trees)", (lx + 276, self.y_title), 0.55)

        # zoom section labels and lane backgrounds
        text(img, "Thorax speed", (12, self.sp_top + 22), 0.5, DIM)
        text(img, f"(0-{SPEED_MAX:.0f} mm/s)", (12, self.sp_top + 42), 0.45, DIM)
        text(img, "Heuristic", (34, self.lh_top + 18), 0.55)
        text(img, "Model", (34, self.lm_top + 18), 0.55)
        for top in (self.lh_top, self.lm_top):
            cv2.rectangle(img, (self.x0, top), (self.x1 - 1, top + self.lane_h - 1), LANE_BG, -1)
        # threshold line (dashed)
        yth = self._speed_y(SPEED_THRESH)
        for x in range(self.x0, self.x1, 12):
            cv2.line(img, (x, yth), (min(x + 6, self.x1 - 1), yth), (120, 120, 200), 1)
        # time ticks for the scrolling window
        for s in range(-WINDOW_S, WINDOW_S + 1, 5):
            x = self.x0 + int(round((s + WINDOW_S) / (2 * WINDOW_S) * (self.plot_w - 1)))
            cv2.line(img, (x, self.lm_top + self.lane_h + 2), (x, self.lm_top + self.lane_h + 8), DIM, 1)
            lab = "now" if s == 0 else f"{s:+d} s"
            (tw, _), _ = cv2.getTextSize(lab, FONT, 0.42, 1)
            text(img, lab, (x - tw // 2, self.ticks_y), 0.42, DIM)

        # overview (full recording), max-pooled so short bouts stay visible
        text(img, "Full recording", (12, self.ov_label_y + 4), 0.5, DIM)
        text(img, "Heuristic", (34, self.oh_top + 12), 0.45)
        text(img, "Model", (34, self.om_top + 12), 0.45)
        edges = np.linspace(0, self.n, self.plot_w + 1).astype(int)
        for top, mask, color in ((self.oh_top, self.heur, HEUR), (self.om_top, self.model, MODEL)):
            cv2.rectangle(img, (self.x0, top), (self.x1 - 1, top + self.ov_h - 1), LANE_BG, -1)
            cs = np.concatenate([[0], np.cumsum(mask)])
            on = (cs[edges[1:]] - cs[edges[:-1]]) > 0
            img[top:top + self.ov_h, self.x0:self.x1][:, on] = color
        return img

    def _speed_y(self, v):
        v = np.clip(v, 0, SPEED_MAX)
        return (self.sp_top + self.sp_h - 1 - np.round(v / SPEED_MAX * (self.sp_h - 1))).astype(int)

    def render(self, f: int) -> np.ndarray:
        img = self.bg.copy()
        idx = f + self.offsets
        inside = (idx >= 0) & (idx < self.n)
        idx_c = np.clip(idx, 0, self.n - 1)

        for top, mask, color in ((self.lh_top, self.heur, HEUR), (self.lm_top, self.model, MODEL)):
            on = mask[idx_c] & inside
            img[top:top + self.lane_h, self.x0:self.x1][:, on] = color

        sp = self.speed[idx_c]
        ok = inside & np.isfinite(sp)
        ys = self._speed_y(np.nan_to_num(sp))
        xs = np.arange(self.x0, self.x1)
        # draw contiguous valid runs as polylines
        breaks = np.flatnonzero(np.diff(ok.astype(int)) != 0) + 1
        for seg in np.split(np.arange(len(ok)), breaks):
            if len(seg) > 1 and ok[seg[0]]:
                pts = np.column_stack([xs[seg], ys[seg]]).astype(np.int32)
                cv2.polylines(img, [pts], False, SPEED, 1, cv2.LINE_AA)

        xc = self.x0 + self.plot_w // 2
        cv2.line(img, (xc, self.sp_top - 2), (xc, self.lm_top + self.lane_h + 1), PLAYHEAD, 1)

        # live indicators: filled when the detector says "walking" at this frame
        for top, mask, color in ((self.lh_top, self.heur, HEUR), (self.lm_top, self.model, MODEL)):
            live = 0 <= f < self.n and mask[f]
            cv2.circle(img, (18, top + 13), 8, color, -1 if live else 2, cv2.LINE_AA)

        # overview playhead and clock
        xo = self.x0 + int(round(min(f, self.n - 1) / max(self.n - 1, 1) * (self.plot_w - 1)))
        cv2.line(img, (xo, self.oh_top - 4), (xo, self.om_top + self.ov_h + 3), PLAYHEAD, 2)
        clock = f"{fmt_time(f)} / {fmt_time(self.n)}   frame {f}"
        (tw, _), _ = cv2.getTextSize(clock, FONT, 0.5, 1)
        text(img, clock, (self.w - MARGIN_R - tw, self.y_title), 0.5, DIM)
        return img


def render_video(video_id: str, model, start: int = 0, n_out: int | None = None) -> str:
    slp = find_slp(video_id)
    group = os.path.basename(os.path.dirname(slp)).replace("_slps", "").replace("_", " ")
    labels = sio.load_slp(slp, open_videos=False)
    if len(labels.tracks) != 1:
        print(f"warning: {video_id} has {len(labels.tracks)} tracks; using track 0")
    fly = get_bodypart_coords(labels, 0, smoothing=False)
    src = os.path.join(VIDEO_DIR, os.path.basename(labels.videos[0].filename))

    cap = cv2.VideoCapture(src)
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    n = max(n_video, len(fly["thorax1"]))
    bm = detect_walking_bouts(fly, "model", model, **MODEL_PARAMS)
    bh = detect_walking_bouts(fly, "heuristic", None, **HEURISTIC_PARAMS)
    speed = np.full(n, np.nan)
    sp = _thorax_displacements(fly["thorax1"], 1) * FPS / PX_PER_MM
    sp[fly["nan_frames"]] = np.nan
    speed[:len(sp)] = sp
    panel = Panel(w, n_video, bouts_to_mask(bh, n), bouts_to_mask(bm, n), speed, video_id, group)

    clip = n_out is not None
    suffix = f"_test_{start}" if clip else ""
    out = os.path.join(VIDEO_DIR, f"{video_id}_walking_bouts_timeline{suffix}.mp4")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h + PANEL_H}", "-r", f"{fps}", "-i", "-"]
    if not clip:   # keep the original (silent) audio track
        cmd += ["-i", src, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    last = n_video if n_out is None else min(n_video, start + n_out)
    t0 = time.time()
    f = start
    while f < last:
        ok, frame = cap.read()
        if not ok:
            break
        proc.stdin.write(np.vstack([frame, panel.render(f)]).tobytes())
        f += 1
        if (f - start) % 6000 == 0:
            print(f"  {video_id}: {f - start}/{last - start} frames ({(f - start) / (time.time() - t0):.0f} fps)", flush=True)
    cap.release()
    proc.stdin.close()
    proc.wait()
    print(f"{video_id}: wrote {os.path.relpath(out, ROOT)} ({f - start} frames, "
          f"heuristic {int(panel.heur.sum()) / FPS:.0f} s vs model {int(panel.model.sum()) / FPS:.0f} s walking, "
          f"{time.time() - t0:.0f} s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+", help="video IDs, e.g. IM081")
    ap.add_argument("--start", type=int, default=0, help="first frame (test clips)")
    ap.add_argument("--frames", type=int, default=None, help="number of frames (test clips)")
    args = ap.parse_args()
    model = load_model()
    for vid in args.ids:
        render_video(vid, model, args.start, args.frames)


if __name__ == "__main__":
    main()
