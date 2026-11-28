"""
Combine the out-of-fold predictions of every model and compare them on the same clips.

Reads whichever of these exist in the Data folder (default: the Data folder next to this script):
  oof_feature_probs.csv    best feature model    (EvaluateCoreDataset.py)
  oof_sequence_probs.csv   skeleton TCN          (trainSequenceModel.py)
  oof_video_probs.csv      V-JEPA 2 video probe  (trainVideoProbe.py)

Fusion is a plain average of class probabilities with equal weights, fixed in advance.
Weights are never tuned on the results, because every clip's prediction is already a
test prediction; tuning on them would inflate the score.

Reports, all on the clips that every model has:
  - accuracy and macro-F1 for each model alone and for every combination
  - recall per action for each model alone and for all models fused, which shows whether
    the video branch fixes the hand-tool tasks the skeleton misses
  - McNemar tests: is the full fusion's improvement over each single model larger than
    chance? (paired test on the same clips)

Examples:
  python fuseModels.py
  python fuseModels.py --features-name kinetics_pose_features.csv
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

import poseUtils

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAC_DATA_DIR = "/Users/srivatsaviswanadhula/Fall_2026_Semester/AutoIC/src/Transformer/Data"
DEFAULT_DATA_DIR = MAC_DATA_DIR if os.path.exists(MAC_DATA_DIR) else os.path.join(SCRIPT_DIR, "Data")

MODELS = [
    ("Features", "oof_feature_probs.csv"),
    ("Skeleton TCN", "oof_sequence_probs.csv"),
    ("Video (V-JEPA 2)", "oof_video_probs.csv"),
]


def load_models(data_dir, prefix):
    loaded = {}
    for name, filename in MODELS:
        path = os.path.join(data_dir, prefix + filename)
        if os.path.exists(path):
            loaded[name] = pd.read_csv(path)
            print(f"  {name:18s} {path} ({len(loaded[name])} clips)")
        else:
            print(f"  {name:18s} not found ({prefix + filename})")
    return loaded


def align(loaded):
    """Keep clips present in every file; check classes and folds agree."""
    names = list(loaded)
    class_sets = [sorted(c[len("prob_"):] for c in t.columns if c.startswith("prob_")) for t in loaded.values()]
    classes = class_sets[0]
    for name, found in zip(names, class_sets):
        if found != classes:
            raise SystemExit(f"{name} has different classes ({found}) from {names[0]} ({classes}). "
                             "Were they trained on the same features CSV?")

    merged = None
    for i, (name, table) in enumerate(loaded.items()):
        part = table[["video", "action", "fold"] + ["prob_" + c for c in classes]].copy()
        part = part.drop_duplicates(subset=["video", "action"])
        part.columns = ["video", "action", f"fold_{i}"] + [f"{c}__{i}" for c in classes]
        merged = part if merged is None else merged.merge(part, on=["video", "action"])

    fold_columns = [f"fold_{i}" for i in range(len(names))]
    mismatched = (merged[fold_columns].nunique(axis=1) > 1).sum()
    if mismatched:
        raise SystemExit(f"{mismatched} clips are in different folds in different files. Re-run the "
                         "scripts with the same --folds and --seed on the same features CSV.")

    labels = merged["action"].map({c: i for i, c in enumerate(classes)}).values
    probs = {name: merged[[f"{c}__{i}" for c in classes]].values for i, name in enumerate(names)}
    return merged, classes, labels, probs


def mcnemar(correct_a, correct_b):
    """Exact McNemar test: do A and B differ on the clips where exactly one is right?"""
    from scipy.stats import binomtest
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    return only_a, only_b, binomtest(only_a, only_a + only_b, 0.5).pvalue


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--features-name", default="sard_pose_features.csv",
                        help="picks the file prefix, e.g. kinetics_pose_features.csv -> kinetics_oof_*.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    prefix = poseUtils.output_prefix(args.features_name)
    print("Out-of-fold prediction files:")
    loaded = load_models(args.data_dir, prefix)
    if len(loaded) < 2:
        raise SystemExit("\nNeed at least two of these files to fuse. Run the training scripts first.")

    merged, classes, labels, probs = align(loaded)
    dropped = {name: len(t.drop_duplicates(subset=['video', 'action'])) - len(merged) for name, t in loaded.items()}
    print(f"\nComparing on {len(merged)} clips that every model has", end="")
    print("." if not any(dropped.values()) else
          " (left out: " + ", ".join(f"{n} {d}" for n, d in dropped.items() if d) + ").")
    print("Scores can differ slightly from each script's own output when clips are left out.\n")

    names = list(probs)
    rows, fused = [], {}
    for size in range(1, len(names) + 1):
        for combo in itertools.combinations(names, size):
            average = np.mean([probs[n] for n in combo], axis=0)
            label = " + ".join(combo)
            fused[label] = average
            pred = average.argmax(1)
            rows.append({"models": label, "accuracy": accuracy_score(labels, pred),
                         "macro_f1": f1_score(labels, pred, average="macro")})
    results = pd.DataFrame(rows)

    pd.set_option("display.width", 200)
    print("=" * 70)
    print("ACCURACY ALONE AND FUSED (equal-weight average of probabilities)")
    print("=" * 70)
    print(results.round(3).to_string(index=False))

    all_label = " + ".join(names)
    recall = {}
    for label in names + ([all_label] if len(names) > 1 else []):
        recall[label if label != all_label else "All fused"] = recall_score(
            labels, fused[label].argmax(1), labels=range(len(classes)), average=None, zero_division=0)
    recall = pd.DataFrame(recall, index=classes)
    counts = pd.Series(np.bincount(labels, minlength=len(classes)), index=classes, name="clips")
    print("\nRecall per action (share of each action's clips recognised correctly):")
    print(pd.concat([counts, recall.round(2)], axis=1).to_string())

    print("\nIs 'All fused' better than each model alone? (exact McNemar test, same clips)")
    fused_correct = fused[all_label].argmax(1) == labels
    for name in names:
        single_correct = probs[name].argmax(1) == labels
        only_fused, only_single, p = mcnemar(fused_correct, single_correct)
        verdict = "significant at 0.05" if p < 0.05 else "not significant"
        print(f"  vs {name:18s} fused right/{name.split()[0]} wrong: {only_fused:3d} | "
              f"reverse: {only_single:3d} | p = {p:.3g} ({verdict})")

    results.to_csv(os.path.join(args.data_dir, prefix + "fusion_results.csv"), index=False)
    recall.to_csv(os.path.join(args.data_dir, prefix + "fusion_recall_per_action.csv"))
    print(f"\nSaved {prefix}fusion_results.csv and {prefix}fusion_recall_per_action.csv to {args.data_dir}")


if __name__ == "__main__":
    main()