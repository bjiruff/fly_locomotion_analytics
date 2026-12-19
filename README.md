# Fly Locomotion Analytics

**How do age and sex change the way *Drosophila* walk?** This project turns
SLEAP pose-tracking of freely walking flies into quantitative measures of walking
speed, gait coordination and step kinematics, and compares old and young males
and females. Forward-walking bouts are detected with boosted trees trained
on hand-labelled video. The young flies are a few days old post-eclosion,
while the old flies are nearly three months old and are nearing death.
By comparing these two age extremes, we aim to quantitatively show how
different aspects of locomotion decline as flies age.

| | Old males | Young males | Old females | Young females |
|---|---|---|---|---|
| Flies | 9 | 11 | 10 | 11 |

Flies were recorded in a circular arena (27 videos with one or two tracked flies
each, 15 min, 60 fps, 1400x1400 px, 37.4 px/mm) and tracked with a 13-point
skeleton (head, thorax, abdomen, wings, eyes and the six legs). 

---

## Pipeline

```mermaid
flowchart LR
    A[Video] --> B[SLEAP pose tracking]
    B --> C[Egocentric<br/>coordinates]
    C --> D[Forward-walking bouts<br/><b>ML classifier</b>]
    D --> E[Gait, speed and<br/>step features]
    E --> F[Fly-level group<br/>comparisons]
    G[Hand labels<br/>labelling GUI] --> D
```

1. **Pose -> body frame.** Each fly's 2-D pose is rotated into its own reference
   frame (thorax at the origin, head along +x), so leg movements can be measured
   relative to the body.
2. **Walking detection.** A classifier labels every frame as forward walking
   or not; only forward-walking bouts are analysed. See below.
3. **Features.** Within each bout: speed, gait (which legs are in swing on each
   frame), swing and stance durations, stride period and step length.

---

## Detecting forward walking

Flies spend most of their time standing, grooming or climbing the arena wall, so
analyses must first find the frames where a fly is walking forward. The original
rule-based detector (thorax speed > 2 mm/s and heading within 30 degrees of the 
direction of movement, for at least 20 frames) misses slow or curving walking and 
fragments bouts on noisy frames.

**Labelling tool.** Open a .slp and mark training regions to review (red) and, 
inside them, explicitly mark the forward-walking bouts (green). Everything else in 
a training region is automatically counted as as "not walking". A heuristic (blue)
helps you find frame ranges where the fly might be walking.

<p align="center"><img src="docs/figures/labeler.png" width="720"
alt="Labelling GUI: video with skeleton overlay, a thorax-speed trace with labelled regions, and timelines of heuristic and model bouts"></p>


**Model.** Each frame is described by ~160 features computed from the pose and
summarised over 0.1–0.5 s windows: body velocity, turning rate, apparent
body length (distance between head and abdomen keypoints), distance to the wall, leg
speeds, foreleg-to-head distance (grooming) and tripod/tetrapod coordination. 
scikit-learn's HistGradientBoostingClassifier outputs walking probabilities
per frame, which are smoothed, thresholded, and turned into bouts.

**Validation.** Neighboring frames are nearly identical, so a random frame split
would inflate accuracy. Instead, whole videos are set aside. The model is
scored on recordings it never saw during training. On a per-frame level,
model precision=0.93, recall=0.94, and F1=0.94.

---

## Results

All comparisons below use the model's walking bouts. Error bands are 95%
confidence intervals across flies: each fly's values are first averaged within
a speed bin, then the per-fly means are averaged. A speed bin is drawn only 
where at least 5 flies contribute, which is why curves for old flies stop at 
lower speeds.

### Old flies walk more slowly

<p align="center"><img src="docs/figures/walking_amount_speed.png" width="720"
alt="Per-fly time spent walking and mean bout speed for each group"></p>

Old flies of both sexes walk at roughly half the speed of young flies
(mean bout speed ≈ 4–5 vs ≈ 10–11 mm/s). How much they walk is not clearly
different. The fraction of time spent walking varies widely between flies,
especially among old females, several of which barely walked.

### Old flies rarely use the tripod gait, even at matched speeds

<p align="center"><img src="docs/figures/gait_vs_speed.png" width="900"
alt="Probability of tripod and tetrapod gait and mean legs in swing versus instantaneous speed"></p>

Young flies shift from tetrapod-like coordination towards the tripod gait as they
speed up. At the same instantaneous speed, old flies use the tripod gait far less
(a few percent of frames, vs 10–20% for young flies at 7–10 mm/s), rely more on
tetrapod coordination and keep fewer legs in the air at once.

<p align="center"><img src="docs/figures/gait_index_vs_speed.png" width="420"
alt="Bout-level gait index versus average bout speed"></p>

The bout-level gait index (−1 = all tetrapod, +1 = all tripod) tells the same
story. By the way, gait index is a metric borrowed from [Mendes et al.](https://doi.org/10.7554/eLife.00231).
For young flies it climbs from tetrapod-dominated to tripod-dominated above
~15 mm/s, while old flies move further towards tetrapod over their (slower)
speed range. This indicates that older flies are unable to properly transition
from tetrapod to tripod gaits, which could reflect atrophied muscles and/or
degraded neural pathways among those that control locomotion.

### Step timing

<p align="center"><img src="docs/figures/step_kinematics_vs_speed.png" width="900"
alt="Stance duration, swing duration, stride period and step length versus average bout speed"></p>

Stance duration, stride period and swing duration all shorten and step length
increases with speed, as expected. Within the speeds old males reach, their swing
phase stays long (~60 ms) where young flies' swing shortens, and their strides
take longer. Old females contribute only a few bins because their bouts are slow
and few.

<details>
<summary>Supplementary: number of legs in swing</summary>

<p align="center"><img src="docs/figures/legs_in_swing_composition.png" width="900"
alt="Stacked fraction of frames with 0 to 6 legs in swing versus speed, per group"></p>

</details>

These comparisons are descriptive. Interestingly, 4, 5, and 6-legs-in-swing 
coordination patterns almost never show up across all speeds for all demographics. 
This indicates that these coordination patterns are not stable leg configurations 
for the fly.

### Old-fly walking is a subset of young-fly walking

To look at leg coordination without choosing features by hand, short windows of
leg movement were embedded with UMAP, replicating the approach of
[DeAngelis et al.](https://doi.org/10.7554/eLife.46409) Each window is 13 frames
(around 217 ms, matched in duration to their 200 ms window recorded at 150 fps) of the
six leg tip positions in the body frame. As in the paper, each leg coordinate's
mean over the window is subtracted, every dimension is then standardized across
windows, and UMAP is fit in 3-D (30 neighbours, min_dist = 0). Unlike the paper,
windows are sampled only from the model's forward-walking bouts (10,000 per group).
Males and females are embedded separately, each pooling both ages. The plots are
rotated so that walking speed increases upwards.

<p align="center"><img src="docs/figures/umap_age_groups.gif" width="820"
alt="Rotating 3-D UMAP embeddings of leg-movement windows for males (top) and females (bottom): both ages together, young flies highlighted, and old flies highlighted"></p>

Walking trajectories form a vase-shaped manifold whose long axis follows walking 
speed. Young flies spread over the whole vase, while old flies are packed into 
its base.

<p align="center"><img src="docs/figures/umap_gait_index.gif" width="600"
alt="The same embeddings with one age group at a time colored by mean gait index, from tetrapod (blue) to tripod (red)"></p>

Colored by gait index, the top of the vase is tripod and the base is tetrapod.
Old flies' windows sit almost entirely in the tetrapod base, a region that young
flies also occupy when they walk slowly. Even though when inspecting videos, old
clearly struggle to move in ways that the young flies do not, it is interesting that 
UMAP did not think that old fly walking looked significantly different from that of 
young flies. Otherwise, the old fly data would have formed a separate cluster. 
Old fly behavior therefore appears to be a subset of young fly behavior, constrained 
to relatively slow speeds and tetrapod coordination, rather than a constituting a 
fundamentally different behavioral repertoire.

---

## Reproducing analysis

Obtain SLEAP-tracked flies and place the resultant .slp files under slps/
Then run the following commands (assuming you have Poetry installed):

```bash
poetry install

# 1. Label forward walking (opens the GUI, expects slps/ and videos/ folders)
poetry run fla-walk-label

# 2. Train classifier  -> models/walk_model.joblib
poetry run fla-walk-train

# 3. Run analysis/analysis.ipynb (writes figures to docs/figures/)
# 4. Run analysis/umap_analysis.ipynb (writes the UMAP GIFs to docs/figures/)
# 5. Regenerate the ML figures
poetry run python analysis/make_ml_figures.py
```

To use the classifier in your own code:

```python
import sleap_io as sio
from fla import get_bodypart_coords, predict_walking_bouts

fly = get_bodypart_coords(sio.load_slp("fly.slp", open_videos=False), track_index=0)
bouts = predict_walking_bouts(fly)   # (N, 2) array of [start, end) frame ranges
```

## Limitations

- Labels come from a single annotator (me)
- Groups are small (9–11 flies), and some videos contain only one tracked fly.
- Old flies rarely walk fast, so old and young flies can only be compared over
  the speeds both reach.
- Swing and stance are inferred from 2-D leg-tip motion in the body frame
  (forward motion > 1 px/frame = swing), not from contact detection.
