"""Machine-learning forward-walking classifier.

* ``fla-walk-label``  -- GUI to label frame ranges in videos
* ``fla-walk-train``  -- train + cross-validate the model from your labels
* ``predict_walking_bouts(fly)`` -- drop-in replacement for
  ``get_frames_when_walking_forward`` in analysis code
"""
from .features import compute_features
from .labels import LabelStore, binary_to_ranges, ranges_to_binary
from .model import (
    detect_walking_bouts,
    load_model,
    postprocess,
    predict_walking_bouts,
    predict_walking_proba,
    train,
)
