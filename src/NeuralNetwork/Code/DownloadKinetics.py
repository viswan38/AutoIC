"""
Download only the construction and metalworking classes of Kinetics-700-2020.

Uses FiftyOne's dataset zoo, which fetches the clips of the requested classes from
YouTube one by one, so the full dataset (hundreds of thousands of clips) is never
downloaded. Clips are saved one folder per class:

    <dataset-dir>/<split>/<class>/<clip>.mp4

and --merge also builds <dataset-dir>/merged/<class>/ (train + validation together),
which is the layout processSARD.py expects:

    python processSARD.py --dataset <dataset-dir>/merged --output-dir <new data folder>

Setup (once):
    pip install fiftyone

Notes:
  - Some clips can no longer be downloaded because the YouTube video was removed or made
    private. Those are skipped; the counts at the end show what you actually got.
  - Start small (--max-per-class 50) to check speed and disk use, then rerun with a larger
    number. Clips already downloaded are reused.
  - The test split has no labels, so only train and validation are used.
  - The clips come from YouTube; check how you may use them before publishing results
    that include frames or videos.

Examples:
    python downloadKinetics.py --group metal --max-per-class 50
    python downloadKinetics.py --group all --max-per-class 300 --merge
    python downloadKinetics.py --classes "welding" "bending metal"
"""

import argparse
import os

METALWORKING = [
    "welding",
    "bending metal",
    "polishing metal",
    "making horseshoes",
    "using a power drill",
    "using a sledge hammer",
    "using a wrench",
    "using circular saw",
]

CONSTRUCTION = [
    "laying bricks",
    "laying concrete",
    "laying stone",
    "laying tiles",
    "plastering",
    "sawing wood",
    "building shed",
    "bulldozing",
    "chiseling stone",
]

GROUPS = {"metal": METALWORKING, "construction": CONSTRUCTION, "all": METALWORKING + CONSTRUCTION}
DEFAULT_DIR = "/Users/srivatsaviswanadhula/Fall_2026_Semester/AutoIC/Kinetics700"
VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".avi", ".mov")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", choices=sorted(GROUPS), default="metal")
    parser.add_argument("--classes", nargs="+", default=None, help="exact Kinetics class names (overrides --group)")
    parser.add_argument("--splits", nargs="+", default=["train", "validation"], choices=["train", "validation"])
    parser.add_argument("--max-per-class", type=int, default=100, help="clips per class per split")
    parser.add_argument("--dataset-dir", default=DEFAULT_DIR)
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads")
    parser.add_argument("--merge", action="store_true",
                        help="also build <dataset-dir>/merged/<class>/ with train and validation together")
    return parser.parse_args()


def count_clips(folder):
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(VIDEO_EXTENSIONS))


def main():
    args = parse_args()
    try:
        import fiftyone.zoo as foz
    except ImportError:
        raise SystemExit("FiftyOne is not installed. Run:  pip install fiftyone")

    classes = args.classes or GROUPS[args.group]
    os.makedirs(args.dataset_dir, exist_ok=True)
    print(f"Downloading {len(classes)} classes, up to {args.max_per_class} clips each, "
          f"splits {args.splits}, into {args.dataset_dir}\n")

    failed = []
    for split in args.splits:
        for name in classes:
            print(f"[{split}] {name}")
            try:
                # one class at a time, so --max-per-class applies to each class
                dataset = foz.load_zoo_dataset(
                    "kinetics-700-2020",
                    split=split,
                    classes=[name],
                    max_samples=args.max_per_class,
                    dataset_dir=args.dataset_dir,
                    num_workers=args.workers,
                    dataset_name=f"kinetics-{split}-{name}".replace(" ", "-"),
                    drop_existing_dataset=True,
                )
                dataset.delete()   # only the files on disk are needed, not FiftyOne's database entry
            except Exception as error:   # an unknown class name or a network problem; keep going
                failed.append((split, name, str(error)))
                print("   failed:", error)

    print("\nClips on disk:")
    print(f"{'class':24s} " + " ".join(f"{s:>10s}" for s in args.splits))
    for name in classes:
        counts = [count_clips(os.path.join(args.dataset_dir, s, name)) for s in args.splits]
        print(f"{name:24s} " + " ".join(f"{c:10d}" for c in counts))

    if args.merge:
        merged = os.path.join(args.dataset_dir, "merged")
        for name in classes:
            target = os.path.join(merged, name)
            os.makedirs(target, exist_ok=True)
            for split in args.splits:
                source = os.path.join(args.dataset_dir, split, name)
                if not os.path.isdir(source):
                    continue
                for f in os.listdir(source):
                    link = os.path.join(target, f)
                    if f.lower().endswith(VIDEO_EXTENSIONS) and not os.path.exists(link):
                        os.symlink(os.path.join(source, f), link)
        print(f"\nMerged folder (one subfolder per class): {merged}")
        print(f"Next: python processSARD.py --dataset \"{merged}\" --output-dir <a new data folder>")

    if failed:
        print("\nThese could not be downloaded (check the class name spelling or your connection):")
        for split, name, error in failed:
            print(f"  [{split}] {name}: {error[:120]}")


if __name__ == "__main__":
    main()