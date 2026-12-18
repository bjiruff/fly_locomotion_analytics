"""Command-line training: ``fla-walk-train``.

Reads your labels, cross-validates the model against the existing heuristic
(get_frames_when_walking_forward), fits a final model on every label and saves
it to models/walk_model.joblib.
"""
from __future__ import annotations

import argparse

import numpy as np

from .labels import LabelStore
from .model import train


def _fmt(m: dict) -> str:
    return (f"precision {m['precision']:.3f}   recall {m['recall']:.3f}   "
            f"F1 {m['f1']:.3f}   accuracy {m['accuracy']:.3f}")


def print_report(r: dict) -> None:
    print("\n" + "=" * 72)
    print(f"Cross-validated frame-level performance (held out by {r['grouping']})")
    print("=" * 72)
    print(f"Heuristic           : {_fmt(r['heuristic'])}")
    print(f"Model (thr 0.50)    : {_fmt(r['model_default'])}")
    print(f"Model (thr {r['best_threshold']:.2f})    : {_fmt(r['model_tuned'])}   <- saved")
    print("\nPer fly F1 (model / heuristic):")
    for f in r["per_fly"]:
        slp, track = f["key"]
        if np.isnan(f["model_f1"]) and np.isnan(f["heuristic_f1"]):
            scores = "n/a (no walking labelled or predicted)"
        else:
            scores = f"{f['model_f1']:.3f} / {f['heuristic_f1']:.3f}"
        print(f"  {slp} fly {track}: {scores}  ({f['n']:,} frames)")
    print("\nprecision = of frames called walking, fraction that really were")
    print("recall    = of real walking frames, fraction that were found")
    print("F1        = balance of the two (1.0 is perfect)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train the forward-walking classifier.")
    ap.add_argument("--labels", help="labels CSV (default labels/walking_labels.csv)")
    ap.add_argument("--out", help="model path (default models/walk_model.joblib)")
    ap.add_argument("--no-cv", action="store_true", help="skip cross-validation")
    ap.add_argument("--no-cache", action="store_true", help="recompute features")
    ap.add_argument("--importance", action="store_true",
                    help="print the 20 most useful features (slower)")
    args = ap.parse_args(argv)

    store = LabelStore(args.labels)
    c = store.counts()
    print(f"Labels: {store.path}\n  {c['region']:,} frames in training regions: "
          f"{c['walk']:,} walking, {c['not_walk']:,} not walking")
    bundle = train(store, args.out, run_cv=not args.no_cv, use_cache=not args.no_cache)
    if bundle["cv_report"]:
        print_report(bundle["cv_report"])

    if args.importance:
        from sklearn.inspection import permutation_importance
        from .model import Dataset
        ds = Dataset(store, verbose=False)
        X, y = ds.stack(range(len(ds.flies)))
        rng = np.random.default_rng(0)
        sub = rng.choice(len(y), size=min(len(y), 20000), replace=False)
        print("\nComputing permutation importance (on training data, for intuition only) ...")
        imp = permutation_importance(bundle["model"], X[sub], y[sub], n_repeats=3,
                                     random_state=0, scoring="f1")
        order = np.argsort(imp.importances_mean)[::-1][:20]
        for i in order:
            print(f"  {bundle['feature_names'][i]:32s} {imp.importances_mean[i]:.4f}")


if __name__ == "__main__":
    main()
