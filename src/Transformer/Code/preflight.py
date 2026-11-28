"""
Pre-flight check for the V-JEPA 2 extraction job on Gautschi.

Run this on the LOGIN NODE before submitting (no GPU needed, takes ~1-2 minutes).
It checks everything that could make the GPU job fail after waiting in the queue:
  - Python packages import, transformers is new enough
  - the V-JEPA 2 weights are already downloaded (compute nodes may not have internet)
  - the pose features CSV and every video it lists can be found
  - a few videos actually decode with OpenCV
  - there is enough disk space for the output
  - the fusion inputs from your laptop are present (warning only)

Usage (same paths you will pass to extractVideoFeatures.py):
  python preflight.py --dataset $RCAC_SCRATCH/CoreSet --data-dir $RCAC_SCRATCH/Data
"""

import argparse
import os
import random
import shutil
import sys

problems, warnings = [], []


def ok(message):
    print("  OK   ", message)


def fail(message):
    print("  FAIL ", message)
    problems.append(message)


def warn(message):
    print("  WARN ", message)
    warnings.append(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="folder with one subfolder per action")
    parser.add_argument("--data-dir", required=True, help="folder with the pose features CSV")
    parser.add_argument("--features-name", default="sard_pose_features.csv")
    parser.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    parser.add_argument("--decode-samples", type=int, default=3)
    args = parser.parse_args()

    print("\n1. Packages")
    try:
        import cv2, numpy, pandas, sklearn, scipy, torch  # noqa: F401
        ok(f"torch {torch.__version__}, opencv {cv2.__version__}")
        ok("CUDA visible here" if torch.cuda.is_available()
           else "no GPU on this node (expected on the login node)")
    except ImportError as error:
        fail(f"missing package: {error}")
    try:
        import transformers
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        if (major, minor) >= (4, 53):
            ok(f"transformers {transformers.__version__}")
        else:
            fail(f"transformers {transformers.__version__} is too old; need >= 4.53")
    except ImportError:
        fail("transformers is not installed")

    print("\n2. Your scripts")
    for name in ("extractVideoFeatures.py", "poseUtils.py"):
        if os.path.exists(name):
            ok(f"{name} found in {os.getcwd()}")
        else:
            fail(f"{name} not in the current folder; run preflight.py from your Code folder")
    try:
        import poseUtils
        from extractVideoFeatures import read_window
        ok("extractVideoFeatures.py and poseUtils.py import cleanly")
    except Exception as error:
        fail(f"could not import your scripts: {error}")
        read_window = None

    print("\n3. Model weights (must be cached before the job; compute nodes may lack internet)")
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(args.model, local_files_only=True)
        ok(f"{args.model} is cached at {path}")
    except Exception:
        fail(f"{args.model} is not downloaded yet. Run on the login node:\n"
             f"         python -c \"from transformers import AutoModel; "
             f"AutoModel.from_pretrained('{args.model}')\"")

    print("\n4. Pose features CSV and videos")
    csv_path = os.path.join(args.data_dir, args.features_name)
    rows = []
    if not os.path.exists(csv_path):
        fail(f"{csv_path} not found; copy it from your laptop")
    else:
        import pandas as pd
        df = pd.read_csv(csv_path).dropna(subset=["action"])
        ok(f"{csv_path}: {len(df)} clips, {df['action'].nunique()} actions")
        rows = list(zip(df["action"], df["video"]))
        missing = [os.path.join(args.dataset, str(a), str(v)) for a, v in rows
                   if not os.path.exists(os.path.join(args.dataset, str(a), str(v)))]
        if missing:
            fail(f"{len(missing)} of {len(rows)} videos not found, e.g. {missing[:3]}")
        else:
            ok(f"all {len(rows)} videos found under {args.dataset}")

    print("\n5. Decoding a few videos")
    if read_window and rows:
        for action, video in random.Random(0).sample(rows, min(args.decode_samples, len(rows))):
            path = os.path.join(args.dataset, str(action), str(video))
            try:
                frames, _, fps = read_window(path, poseUtils.DEFAULT_MAX_SECONDS, 256)
                ok(f"{action}/{video}: {len(frames)} frames at {fps:.0f} fps")
            except Exception as error:
                fail(f"{action}/{video} did not decode: {error}")

    print("\n6. Disk space")
    if os.path.isdir(args.data_dir):
        free_gb = shutil.disk_usage(args.data_dir).free / 1e9
        (ok if free_gb > 10 else fail)(f"{free_gb:.0f} GB free in {args.data_dir} (need ~3 GB)")

    print("\n7. Fusion inputs (only needed later, for fuseModels.py)")
    prefix = poseUtils.output_prefix(args.features_name) if read_window else ""
    for name in ("oof_sequence_probs.csv", "oof_feature_probs.csv"):
        path = os.path.join(args.data_dir, prefix + name)
        if os.path.exists(path):
            ok(f"{prefix + name} present")
        else:
            warn(f"{prefix + name} not here; fine if you will fuse on your laptop")

    print("\n" + "=" * 60)
    if problems:
        print(f"NOT READY: fix {len(problems)} problem(s) above before submitting.")
        sys.exit(1)
    print(f"READY to submit ({len(warnings)} warning(s)).")


if __name__ == "__main__":
    main()