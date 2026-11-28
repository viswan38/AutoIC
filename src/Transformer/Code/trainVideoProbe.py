"""
Train a small attentive probe on frozen V-JEPA 2 features (from extractVideoFeatures.py).

The encoder stays frozen; only this probe learns. It has ~0.5M parameters, so it trains in
minutes on a laptop, while the TCN's skeleton branch and this video branch can be tested
on exactly the same clips and folds.

Model:
  input   saved V-JEPA 2 tokens: per 2 s segment, 8 time steps x 16 spatial tokens x 1024
  probe   project to 256, add time/space position, then one learned query attends over all
          tokens of the clip (attentive pooling, as in the V-JEPA 2 paper) -> classes

Evaluation matches trainSequenceModel.py:
  - the same grouped 5-fold split (poseUtils.assign_folds on the same CSV, same seed), so
    clips from one YouTube video are never in both training and test
  - class-weighted loss, label smoothing, fixed epoch count (no early stopping on the test fold)
  - out-of-fold probabilities saved as oof_video_probs.csv, in the same format as
    oof_sequence_probs.csv, so fuseModels.py can combine them
  - early recognition: each test clip is also classified from only its first
    0.5 / 1 / 2 / 3 s (segments that end by then), giving an accuracy-vs-time curve that
    can be compared directly with the TCN's

Examples:
  python trainVideoProbe.py
  python trainVideoProbe.py --epochs 60 --verbose
  python trainVideoProbe.py --features-name kinetics_pose_features.csv
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score

import poseUtils
from extractVideoFeatures import (DEFAULT_DATA_DIR, DEFAULT_OBSERVE_SECONDS, REGULAR,
                                  feature_path, select_for_observation)


# ---------------------------------------------------------------------------
# Data (numpy only)
# ---------------------------------------------------------------------------

def load_features(path):
    with np.load(path) as data:
        return {
            "tokens": data["tokens"],                       # (S, steps, G, D) float16
            "seg_start": data["seg_start"].astype(np.float64),
            "seg_end": data["seg_end"].astype(np.float64),
            "seg_tag": data["seg_tag"].astype(np.float64),
            "duration": float(data["duration"]),
        }


def regular_segments(sample):
    regular = np.flatnonzero(sample["seg_tag"] == REGULAR)
    return regular[np.argsort(sample["seg_start"][regular])]


def train_selection(sample, rng, max_segments, short_prob):
    """
    Random training view of a clip: either one early segment (what the system has seen
    after the first fraction of a second), or a run of 1..max_segments consecutive segments.
    """
    early = np.flatnonzero(sample["seg_tag"] != REGULAR)
    if len(early) and rng.random() < short_prob:
        return np.array([rng.choice(early)])
    regular = regular_segments(sample)
    if len(regular) == 0:
        return np.array([0])
    length = int(rng.integers(1, min(max_segments, len(regular)) + 1))
    start = int(rng.integers(0, len(regular) - length + 1))
    return regular[start: start + length]


def flatten(sample, chosen, rng=None, token_drop=0.0):
    """Selected segments -> tokens (N, D) with time and space position indices."""
    tokens = sample["tokens"][chosen]                      # (k, steps, G, D)
    k, steps, grid, dim = tokens.shape
    pos_t = np.broadcast_to(np.arange(steps)[None, :, None], (k, steps, grid)).reshape(-1)
    pos_g = np.broadcast_to(np.arange(grid)[None, None, :], (k, steps, grid)).reshape(-1)
    tokens = tokens.reshape(-1, dim)
    if rng is not None and token_drop > 0 and len(tokens) > 1:
        keep = rng.random(len(tokens)) >= token_drop
        if keep.any():
            tokens, pos_t, pos_g = tokens[keep], pos_t[keep], pos_g[keep]
    return tokens, pos_t, pos_g


def collate(items):
    """Pad a list of (tokens, pos_t, pos_g) to one batch; mask is True where padded."""
    longest = max(len(t) for t, _, _ in items)
    dim = items[0][0].shape[1]
    x = np.zeros((len(items), longest, dim), dtype=np.float32)
    pos_t = np.zeros((len(items), longest), dtype=np.int64)
    pos_g = np.zeros((len(items), longest), dtype=np.int64)
    pad = np.ones((len(items), longest), dtype=bool)
    for i, (t, pt, pg) in enumerate(items):
        x[i, :len(t)] = t
        pos_t[i, :len(t)] = pt
        pos_g[i, :len(t)] = pg
        pad[i, :len(t)] = False
    return x, pos_t, pos_g, pad


# ---------------------------------------------------------------------------
# Probe and training (PyTorch)
# ---------------------------------------------------------------------------

def build_probe(dim, num_classes, steps, grid, width=256, heads=4, dropout=0.2):
    import torch
    from torch import nn

    class AttentiveProbe(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
            self.time_position = nn.Embedding(steps, width)
            self.space_position = nn.Embedding(grid, width)
            self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
            self.attend = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(width)
            self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(width, num_classes))

        def forward(self, x, pos_t, pos_g, pad):
            h = self.project(x) + self.time_position(pos_t) + self.space_position(pos_g)
            pooled, _ = self.attend(self.query.expand(len(x), -1, -1), h, h, key_padding_mask=pad)
            return self.head(self.norm(pooled[:, 0]))

    return AttentiveProbe()


def pick_device(requested):
    import torch
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(batch, device):
    import torch
    x, pos_t, pos_g, pad = batch
    return (torch.from_numpy(x).to(device), torch.from_numpy(pos_t).to(device),
            torch.from_numpy(pos_g).to(device), torch.from_numpy(pad).to(device))


def train_probe(samples, labels, num_classes, shape, args, device, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    steps, grid, dim = shape
    probe = build_probe(dim, num_classes, steps, grid, width=args.width).to(device)

    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = torch.tensor(counts.sum() / (num_classes * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.1)

    steps_per_epoch = int(np.ceil(len(samples) * args.crops_per_video / args.batch_size))
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.15)

    order = np.repeat(np.arange(len(samples)), args.crops_per_video)
    for epoch in range(args.epochs):
        probe.train()
        rng.shuffle(order)
        total = 0.0
        for step in range(steps_per_epoch):
            batch = order[step * args.batch_size: (step + 1) * args.batch_size]
            if len(batch) == 0:
                continue
            items = []
            for i in batch:
                chosen = train_selection(samples[i], rng, args.max_train_segments, args.short_prob)
                items.append(flatten(samples[i], chosen, rng, args.token_drop))
            x, pos_t, pos_g, pad = to_device(collate(items), device)
            y = torch.from_numpy(labels[batch]).long().to(device)

            optimizer.zero_grad()
            loss = loss_fn(probe(x, pos_t, pos_g, pad), y)
            loss.backward()
            nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
        if args.verbose and (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch + 1}/{args.epochs}  loss {total / steps_per_epoch:.3f}")
    return probe


def predict(probe, samples, device, num_classes, seconds=None, batch_size=16):
    """Class probabilities per clip, from all its segments or only its first `seconds`."""
    import torch

    probe.eval()
    out = np.zeros((len(samples), num_classes))
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            items = []
            for sample in samples[start: start + batch_size]:
                if seconds is None:
                    chosen = regular_segments(sample)
                    chosen = chosen if len(chosen) else np.array([0])
                else:
                    chosen = select_for_observation(sample["seg_start"], sample["seg_end"],
                                                    sample["seg_tag"], seconds)
                items.append(flatten(sample, chosen))
            logits = probe(*to_device(collate(items), device))
            out[start: start + len(items)] = torch.softmax(logits, dim=1).cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--features-name", default="sard_pose_features.csv",
                        help="the same pose CSV used by trainSequenceModel.py (defines clips and folds)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--crops-per-video", type=int, default=2, help="random views per clip per epoch")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--max-train-segments", type=int, default=4,
                        help="longest run of 2 s segments in one training view")
    parser.add_argument("--short-prob", type=float, default=0.3,
                        help="share of training views that are a single early segment")
    parser.add_argument("--token-drop", type=float, default=0.1, help="random token dropout in training")
    parser.add_argument("--observe-seconds", type=float, nargs="*", default=DEFAULT_OBSERVE_SECONDS)
    parser.add_argument("--device", default=None, help="cpu, cuda or mps (default: best available)")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def report_early(early, full, labels, classes, prefix, data_dir):
    rows, per_class = [], {}
    settings = [(f"{s:g} s", early[s]) for s in sorted(early)] + [("full clip", full)]
    full_accuracy = accuracy_score(labels, full.argmax(1))
    for name, probs in settings:
        pred = probs.argmax(1)
        accuracy = accuracy_score(labels, pred)
        rows.append({"observed": name, "accuracy": accuracy,
                     "macro_f1": f1_score(labels, pred, average="macro"),
                     "share_of_full_clip_accuracy": accuracy / full_accuracy if full_accuracy else np.nan})
        per_class[name] = recall_score(labels, pred, labels=range(len(classes)), average=None, zero_division=0)
    curve = pd.DataFrame(rows)
    per_class = pd.DataFrame(per_class, index=classes)

    print("\n" + "=" * 70)
    print("EARLY OBSERVATION (video branch): accuracy from only the first N seconds")
    print("=" * 70)
    print(curve.round(3).to_string(index=False))
    print("\nRecall per action (rows) by seconds observed (columns):")
    print(per_class.round(2).to_string())
    curve.to_csv(os.path.join(data_dir, prefix + "video_early_observation_curve.csv"), index=False)
    per_class.to_csv(os.path.join(data_dir, prefix + "video_early_observation_per_class.csv"))


def main():
    args = parse_args()
    prefix = poseUtils.output_prefix(args.features_name)
    df = pd.read_csv(os.path.join(args.data_dir, args.features_name))
    df = df.dropna(subset=["action"]).reset_index(drop=True).copy()

    # folds are assigned on the full CSV so they match trainSequenceModel.py exactly
    folds_all, _ = poseUtils.assign_folds(df, n_splits=args.folds, seed=args.seed)
    paths = [feature_path(args.data_dir, args.features_name, a, v) for a, v in zip(df["action"], df["video"])]
    exists = np.array([os.path.exists(p) for p in paths])
    if not exists.any():
        raise SystemExit("No feature files found. Run extractVideoFeatures.py first.")
    if (~exists).any():
        print(f"Warning: {int((~exists).sum())} of {len(df)} clips have no video features and will be skipped")
    df = df.assign(fold=folds_all, feature_file=paths)[exists].reset_index(drop=True)

    classes = sorted(df["action"].unique())
    labels = df["action"].map({c: i for i, c in enumerate(classes)}).values
    folds = df["fold"].values
    device = pick_device(args.device)

    print(f"Loading video features for {len(df)} clips...")
    samples = [load_features(p) for p in df["feature_file"]]
    _, steps, grid, dim = samples[0]["tokens"].shape
    segments = np.array([len(regular_segments(s)) for s in samples])
    print(f"Tokens per segment: {steps} time steps x {grid} spatial x {dim} | "
          f"segments per clip: median {np.median(segments):.0f}, max {segments.max()}")
    print(f"Training on {device} | {len(classes)} classes | {args.folds} grouped folds\n")

    observe = sorted(set(args.observe_seconds or []))
    early = {s: np.zeros((len(df), len(classes))) for s in observe}
    probabilities = np.zeros((len(df), len(classes)))
    for fold in sorted(np.unique(folds)):
        started = time.time()
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        probe = train_probe([samples[i] for i in train], labels[train], len(classes),
                            (steps, grid, dim), args, device, seed=args.seed + fold)
        test_samples = [samples[i] for i in test]
        probabilities[test] = predict(probe, test_samples, device, len(classes))
        text = ""
        for s in observe:
            early[s][test] = predict(probe, test_samples, device, len(classes), seconds=s)
            text += f" | {s:g}s {accuracy_score(labels[test], early[s][test].argmax(1)):.3f}"
        accuracy = accuracy_score(labels[test], probabilities[test].argmax(1))
        print(f"Fold {fold + 1}/{args.folds}: accuracy {accuracy:.3f}{text} "
              f"({len(test)} clips, {time.time() - started:.0f} s)")

    predictions = probabilities.argmax(1)
    print("\n" + "=" * 70)
    print("V-JEPA 2 VIDEO PROBE (out-of-fold, grouped by source video)")
    print("=" * 70)
    print(f"Accuracy {accuracy_score(labels, predictions):.3f} | "
          f"macro-F1 {f1_score(labels, predictions, average='macro'):.3f}\n")
    print(classification_report(labels, predictions, labels=range(len(classes)),
                                target_names=classes, zero_division=0, digits=3))
    matrix = pd.DataFrame(confusion_matrix(labels, predictions, labels=range(len(classes))),
                          index=classes, columns=[c[:7] for c in classes])
    pd.set_option("display.width", 200)
    print("Confusion matrix (rows = true action, columns = predicted):")
    print(matrix.to_string())

    def save(probs, name):
        table = pd.DataFrame(probs, columns=["prob_" + c for c in classes])
        table.insert(0, "fold", folds)
        table.insert(0, "action", df["action"])
        table.insert(0, "video", df["video"])
        table.to_csv(os.path.join(args.data_dir, name), index=False)

    save(probabilities, prefix + "oof_video_probs.csv")
    for s in observe:
        save(early[s], prefix + f"oof_video_probs_first_{s:g}s.csv")
    print(f"\nSaved out-of-fold probabilities to {os.path.join(args.data_dir, prefix + 'oof_video_probs.csv')}")

    if observe:
        report_early(early, probabilities, labels, classes, prefix, args.data_dir)
    print("\nNext: python fuseModels.py")


if __name__ == "__main__":
    main()