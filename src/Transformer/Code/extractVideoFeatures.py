"""
Extract frozen V-JEPA 2 video features for every clip in the pose features CSV.

This is the "appearance" branch of the two-stream model. The skeleton TCN sees how the
worker's body moves; V-JEPA 2 sees the video itself, so it can pick up tools, materials
and the scene that body joints miss (polishing, sawing, measuring).

The V-JEPA 2 encoder is frozen: it is only run once per clip, and its outputs are saved.
trainVideoProbe.py then trains a small attentive probe on the saved features, which is
cheap enough for a laptop. Only this script needs a GPU.

What it does for each clip:
  1. Reads the same window as processSARD.py: clips longer than --max-seconds (20 s) are
     trimmed to their middle portion, so both branches see the same footage.
  2. Cuts the window into back-to-back 2 s segments of 16 frames (8 fps).
  3. Also builds extra segments that end exactly at each --observe-seconds point
     (0.5, 1, 2, 3 s by default), so the probe can be tested on only the start of a clip,
     like the TCN's early-recognition test. They only use frames seen by that point.
  4. Runs each segment through the frozen encoder and averages its tokens down to a small
     spatial grid (4 x 4 by default) per time step, to keep files small.

Output (in --data-dir, default: the Data folder next to this script):
  <prefix>video_features/<action>/<video>.npz   tokens (segments, 8, grid*grid, 1024) as
                                                float16, plus segment times and tags
  <prefix>video_feature_index.csv               one row per clip, for checking the run

Requirements (one-time):
  pip install --upgrade "transformers>=4.53" accelerate
  The first run downloads the model weights (~1.3 GB for ViT-L).

Examples:
  python extractVideoFeatures.py --limit 5            # quick test on 5 clips
  python extractVideoFeatures.py                      # all SARD clips
  python extractVideoFeatures.py --dataset /path/to/CoreSet --data-dir /path/to/Data
  python extractVideoFeatures.py --dataset ../../Kinetics700/merged \\
      --features-name kinetics_pose_features.csv
"""

import argparse
import math
import os
import time

import cv2
import numpy as np
import pandas as pd

import poseUtils

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAC_DATASET = "/Users/srivatsaviswanadhula/Fall_2026_Semester/AutoIC/CoreSet"
MAC_DATA_DIR = "/Users/srivatsaviswanadhula/Fall_2026_Semester/AutoIC/src/Transformer/Data"
# Off the Mac (e.g. on a GPU cluster), fall back to the same layout relative to this script:
#   AutoIC/src/Transformer/<this script>, AutoIC/src/Transformer/Data, AutoIC/CoreSet
DEFAULT_DATASET = MAC_DATASET if os.path.exists(MAC_DATASET) else os.path.join(SCRIPT_DIR, "..", "..", "CoreSet")
DEFAULT_DATA_DIR = MAC_DATA_DIR if os.path.exists(MAC_DATA_DIR) else os.path.join(SCRIPT_DIR, "Data")

DEFAULT_MODEL = "facebook/vjepa2-vitl-fpc64-256"
DEFAULT_OBSERVE_SECONDS = [0.5, 1.0, 2.0, 3.0]   # same as trainSequenceModel.py

# V-JEPA 2's preprocessing (from its Hugging Face video processor)
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

REGULAR = -1.0   # segment tag for back-to-back segments; early segments are tagged with their N seconds


def feature_dir(data_dir, features_name):
    return os.path.join(data_dir, poseUtils.output_prefix(features_name) + "video_features")


def feature_path(data_dir, features_name, action, video):
    stem = os.path.splitext(os.path.basename(str(video)))[0]
    return os.path.join(feature_dir(data_dir, features_name), str(action), stem + ".npz")


# ---------------------------------------------------------------------------
# Reading frames (no PyTorch needed)
# ---------------------------------------------------------------------------

def read_window(video_path, max_seconds, size, aspect="squash",
                target_fps=poseUtils.DEFAULT_TARGET_FPS):
    """
    Decode the same window processSARD.py analyses and return RGB frames resized for the
    model, with each frame's time in seconds from the start of the window.

    aspect="squash" resizes the whole frame to size x size, so nothing at the edges of a
    wide video (often where the worker or tool is) gets cut off. aspect="crop" keeps the
    shape and cuts the centre square, like V-JEPA 2's own preprocessing.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError("Could not open video: " + str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 1 or fps > 240 or math.isnan(fps):
        fps = 30.0

    # identical window arithmetic to poseUtils.extract_sequence
    step = max(1, int(round(fps / target_fps)))
    max_samples = max(1, int(round(max_seconds * fps / step)))
    window_frames = max_samples * step
    start_frame = (total_frames - window_frames) // 2 if total_frames > window_frames else 0

    frames, times = [], []
    index = -1
    while len(frames) < window_frames:
        if not cap.grab():
            break
        index += 1
        if index < start_frame:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        frames.append(resize_frame(frame, size, aspect))
        times.append((index - start_frame) / fps)
    cap.release()

    if not frames:
        raise IOError("No frames could be decoded from " + str(video_path))
    return np.stack(frames), np.array(times), fps


def resize_frame(frame_bgr, size, aspect):
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if aspect == "squash":
        return cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    scale = size * 1.14 / min(h, w)            # V-JEPA 2: shortest edge 292, centre crop 256
    frame = cv2.resize(frame, (max(size, round(w * scale)), max(size, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return frame[top: top + size, left: left + size]


def plan_segments(duration, segment_seconds, observe_seconds):
    """
    Return a list of (start, end, tag) segments in seconds.

    Regular segments (tag -1) run back to back from the start of the window. If the end
    of the clip is not covered, one more full-length segment is aligned to the end.
    For each observe time N shorter than the clip, an early segment (tag N) is added
    that ends exactly at N, so testing on the first N seconds never uses later frames.
    """
    segments = []
    count = int(math.floor(duration / segment_seconds + 1e-6))
    if count == 0:
        segments.append((0.0, duration, REGULAR))
    else:
        for k in range(count):
            segments.append((k * segment_seconds, (k + 1) * segment_seconds, REGULAR))
        if duration - count * segment_seconds > 0.25 * segment_seconds:
            segments.append((duration - segment_seconds, duration, REGULAR))

    for seconds in sorted(set(observe_seconds or [])):
        if seconds >= duration - 1e-6:
            continue                              # the whole clip is seen; regular segments cover it
        if abs(seconds / segment_seconds - round(seconds / segment_seconds)) < 1e-6:
            continue                              # ends on a segment boundary; regular segments cover it
        segments.append((max(0.0, seconds - segment_seconds), seconds, float(seconds)))
    return segments


def select_for_observation(seg_start, seg_end, seg_tag, seconds):
    """Indices of the segments that use only the first `seconds` of the clip."""
    seg_end, seg_tag = np.asarray(seg_end), np.asarray(seg_tag)
    regular = (seg_tag == REGULAR) & (seg_end <= seconds + 1e-6)
    early = np.isclose(seg_tag, seconds)
    chosen = np.flatnonzero(regular | early)
    if len(chosen) == 0:                         # very short clip: fall back to its first segment
        chosen = np.array([int(np.argmin(seg_end))])
    return chosen


def sample_segment(frames, times, start, end, num_frames):
    """Pick num_frames frames spread evenly over [start, end] (repeats frames if needed)."""
    span = max(end - start, 1e-6)
    targets = start + span * (np.arange(num_frames) + 0.5) / num_frames
    index = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    previous = np.clip(index - 1, 0, len(times) - 1)
    use_previous = np.abs(times[previous] - targets) < np.abs(times[index] - targets)
    return frames[np.where(use_previous, previous, index)]


def pool_tokens(tokens, num_frames, tubelet, grid):
    """
    (B, N, D) encoder tokens -> (B, time steps, grid*grid, D) by averaging patches.

    V-JEPA 2 makes one token per 2 frames x 16 x 16 pixels, so a 16-frame, 256 px segment
    gives 8 x 16 x 16 = 2048 tokens. Averaging each 4 x 4 block of patches keeps rough
    spatial layout (where the tool and hands are) while making files 16x smaller.
    """
    tokens = np.asarray(tokens, dtype=np.float32)
    B, N, D = tokens.shape
    steps = max(1, num_frames // tubelet)
    side = int(round(math.sqrt(N / steps)))
    if steps * side * side != N or side % grid != 0:
        print(f"  Warning: unexpected token layout ({N} tokens); averaging over space instead")
        return tokens.reshape(B, steps, -1, D).mean(axis=2, keepdims=True) if N % steps == 0 \
            else tokens.mean(axis=1, keepdims=True)[:, None]
    block = side // grid
    pooled = tokens.reshape(B, steps, grid, block, grid, block, D).mean(axis=(3, 5))
    return pooled.reshape(B, steps, grid * grid, D)


# ---------------------------------------------------------------------------
# The frozen encoder (PyTorch)
# ---------------------------------------------------------------------------

def pick_device(requested):
    import torch
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_encoder(model_name, device):
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_name)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    config = model.config
    info = {
        "tubelet": int(getattr(config, "tubelet_size", 2)),
        "crop_size": int(getattr(config, "crop_size", 256)),
        "hidden_size": int(getattr(config, "hidden_size", 1024)),
    }
    print(f"Loaded {model_name} on {device} "
          f"({sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters, frozen)")
    return model, info


def make_encoder(model, device):
    """Return a function: uint8 clips (B, T, H, W, 3) -> encoder tokens (B, N, D) as numpy."""
    import torch

    mean = torch.tensor(IMAGE_MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=device).view(1, 1, 3, 1, 1)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def encode(clips):
        x = torch.from_numpy(clips).to(device)
        x = x.permute(0, 1, 4, 2, 3).float().div_(255.0)          # (B, T, 3, H, W)
        x = (x - mean) / std
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if hasattr(model, "get_vision_features"):
                out = model.get_vision_features(x)               # encoder only, skips the predictor
            else:
                out = model(pixel_values_videos=x)
            if hasattr(out, "last_hidden_state"):
                out = out.last_hidden_state
        return out.float().cpu().numpy()

    return encode


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def extract_clip(video_path, encode, args, info):
    size = info["crop_size"]
    frames, times, fps = read_window(video_path, args.max_seconds, size, args.aspect)
    duration = len(frames) / fps
    segments = plan_segments(duration, args.segment_seconds, args.observe_seconds)
    clips = np.stack([sample_segment(frames, times, s, e, args.frames) for s, e, _ in segments])

    pooled = []
    for i in range(0, len(clips), args.batch_size):
        tokens = encode(clips[i: i + args.batch_size])
        pooled.append(pool_tokens(tokens, args.frames, info["tubelet"], args.grid))
    pooled = np.concatenate(pooled).astype(np.float16)

    return {
        "tokens": pooled,                                          # (S, steps, grid*grid, D)
        "seg_start": np.array([s for s, _, _ in segments], dtype=np.float32),
        "seg_end": np.array([e for _, e, _ in segments], dtype=np.float32),
        "seg_tag": np.array([t for _, _, t in segments], dtype=np.float32),
        "duration": np.float32(duration),
        "fps": np.float32(fps),
        "frames_per_segment": np.int32(args.frames),
        "grid": np.int32(args.grid),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="folder with one subfolder per action")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="folder with the pose features CSV")
    parser.add_argument("--features-name", default="sard_pose_features.csv",
                        help="pose features CSV from processSARD.py; decides which clips are processed")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Hugging Face model id; ViT-L is the smallest V-JEPA 2 encoder")
    parser.add_argument("--frames", type=int, default=16, help="frames per segment")
    parser.add_argument("--segment-seconds", type=float, default=2.0, help="16 frames over 2 s = 8 fps")
    parser.add_argument("--max-seconds", type=float, default=poseUtils.DEFAULT_MAX_SECONDS,
                        help="same trimming as processSARD.py")
    parser.add_argument("--observe-seconds", type=float, nargs="*", default=DEFAULT_OBSERVE_SECONDS,
                        help="also build segments ending at these times for the early-recognition test")
    parser.add_argument("--grid", type=int, default=4, choices=[1, 2, 4, 8, 16],
                        help="spatial tokens kept per side after averaging (4 -> 16 per time step)")
    parser.add_argument("--aspect", choices=["squash", "crop"], default="squash",
                        help="squash keeps the whole frame; crop cuts the centre square")
    parser.add_argument("--batch-size", type=int, default=8, help="segments per forward pass")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N clips (for a test)")
    parser.add_argument("--overwrite", action="store_true", help="re-extract clips that already have a file")
    return parser.parse_args()


def main():
    args = parse_args()
    csv_path = os.path.join(args.data_dir, args.features_name)
    if not os.path.exists(csv_path):
        raise SystemExit(f"{csv_path} not found. Run processSARD.py first, or pass --data-dir.")
    df = pd.read_csv(csv_path).dropna(subset=["action"]).reset_index(drop=True)
    if args.limit:
        df = df.groupby("action", group_keys=False).head(max(1, args.limit // df["action"].nunique() + 1)).head(args.limit)
    print(f"{len(df)} clips from {csv_path}")

    device = pick_device(args.device)
    model, info = load_encoder(args.model, device)
    encode = make_encoder(model, device)

    rows, failures = [], []
    started = time.time()
    done = 0
    for number, r in enumerate(df.itertuples(index=False), start=1):
        out_path = feature_path(args.data_dir, args.features_name, r.action, r.video)
        video_path = os.path.join(args.dataset, str(r.action), str(r.video))
        try:
            if os.path.exists(out_path) and not args.overwrite:
                with np.load(out_path) as saved:
                    segments, duration = len(saved["seg_tag"]), float(saved["duration"])
                status = "cached"
            else:
                result = extract_clip(video_path, encode, args, info)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                np.savez_compressed(out_path, **result)
                segments, duration = len(result["seg_tag"]), float(result["duration"])
                done += 1
                status = "extracted"
        except Exception as error:   # one bad file should not stop the whole run
            failures.append((r.action, r.video, str(error)))
            print(f"[{number}/{len(df)}] FAILED {r.action}/{r.video}: {error}")
            continue

        rows.append({"video": r.video, "action": r.action, "segments": segments,
                     "duration_s": round(duration, 2),
                     "feature_file": os.path.relpath(out_path, args.data_dir)})
        remaining = ""
        if done:
            per_clip = (time.time() - started) / done
            remaining = f" | ~{per_clip * (len(df) - number) / 60:.0f} min left"
        print(f"[{number}/{len(df)}] {status:9s} {r.action}/{r.video} | "
              f"{duration:.1f} s, {segments} segments{remaining}")

    index_path = os.path.join(args.data_dir, poseUtils.output_prefix(args.features_name) + "video_feature_index.csv")
    pd.DataFrame(rows).to_csv(index_path, index=False)
    print(f"\nSaved features for {len(rows)} clips under {feature_dir(args.data_dir, args.features_name)}")
    print("Index:", index_path)
    if failures:
        print("\nClips that could not be processed:")
        for action, video, error in failures:
            print(" ", action, "/", video, "-", error)
    print("\nNext: python trainVideoProbe.py")


if __name__ == "__main__":
    main()