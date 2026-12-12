"""Convert qualified Piper recorder episodes into local LeRobot datasets."""

import argparse
import bisect
import csv
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

TRAIN_ID = "zhiku/piper_real_train"
VAL_ID = "zhiku/piper_real_val"
IMAGE_SIZE = 224


def read_episode(folder, instruction, fps):
    with (folder / "frames_aligned.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    stamps = np.array([int(row["camera_received_monotonic_ns"]) for row in rows], dtype=np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError(f"{folder}: invalid observation timestamps")
    times = (stamps - stamps[0]) / 1e9
    states = np.asarray(
        [json.loads(row["joint_positions_rad"]) + [float(row["gripper_width_m"])] for row in rows],
        dtype=np.float32,
    )
    if states.shape != (len(rows), 7) or not np.isfinite(states).all():
        raise ValueError(f"{folder}: invalid joint or gripper state")
    if any(row["task_instruction"] != instruction for row in rows):
        raise ValueError(f"{folder}: instruction mismatch")
    paths = [(folder / row["image_file"]).resolve() for row in rows]
    if any(not path.is_relative_to(folder.resolve()) or not path.is_file() for path in paths):
        raise ValueError(f"{folder}: missing or invalid image path")

    # Associate real JPEGs with a uniform time grid. Split at missing slots so
    # LeRobot's future action windows never jump over a gap.
    segments = []
    segment = []
    previous_index = -1
    for step in range(int(np.floor(times[-1] * fps)) + 1):
        target = step / fps
        right = min(bisect.bisect_left(times, target), len(times) - 1)
        left = max(0, right - 1)
        nearest = min((left, right), key=lambda index: abs(times[index] - target))
        if abs(times[nearest] - target) > 0.5 / fps or nearest <= previous_index:
            if len(segment) >= 11:
                segments.append(segment)
            segment = []
            continue
        segment.append((paths[nearest], states[nearest]))
        previous_index = nearest
    if len(segment) >= 11:
        segments.append(segment)
    if not segments:
        raise ValueError(f"{folder}: no contiguous span of at least 11 observations at {fps} FPS")
    return segments


def split_episodes(raw_dir, fps, holdout_per_task, seed):
    by_task = {}
    for meta_path in sorted(raw_dir.glob("episode_*/episode.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("outcome") != "success" or meta.get("validation", {}).get("qualified") is not True:
            continue
        task = meta["instruction"]
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"{meta_path}: missing task instruction")
        segments = read_episode(meta_path.parent, task, fps)
        by_task.setdefault(task, []).append((meta_path.parent, task, segments))
    if not by_task:
        raise ValueError(f"{raw_dir}: no qualified successful episodes")
    rng = random.Random(seed)
    train, val = [], []
    for task, episodes in sorted(by_task.items()):
        if len(episodes) <= holdout_per_task:
            raise ValueError(f"{task!r}: need at least {holdout_per_task + 1} qualified episodes")
        rng.shuffle(episodes)
        val.extend(episodes[:holdout_per_task])
        train.extend(episodes[holdout_per_task:])
    return train, val


def read_image(path):
    with Image.open(path) as original:
        image = original.convert("RGB")
        image.thumbnail((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
        canvas.paste(image, ((IMAGE_SIZE - image.width) // 2, (IMAGE_SIZE - image.height) // 2))
    return np.array(canvas)


def write_dataset(dataset_class, repo_id, root, episodes, fps):
    dataset = dataset_class.create(
        repo_id=repo_id,
        root=root,
        robot_type="piper_h",
        fps=fps,
        use_videos=False,
        features={
            "wrist_image": {
                "dtype": "image",
                "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {"dtype": "float32", "shape": (7,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
    )
    for folder, task, segments in episodes:
        for segment in segments:
            for (image_path, state), (_, action) in zip(segment, segment[1:]):
                dataset.add_frame({"wrist_image": read_image(image_path), "state": state, "actions": action, "task": task})
            dataset.save_episode()
        print(f"{repo_id}: {folder.name}, {len(segments)} segment(s), {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument(
        "--holdout-per-task",
        type=int,
        default=5,
        help="Number of source episodes to hold out per task (default: 5). Use 0 to train on all episodes.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    if args.holdout_per_task < 0:
        parser.error("--holdout-per-task must be non-negative")

    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    train, val = split_episodes(args.raw_dir, args.fps, args.holdout_per_task, args.seed)
    datasets = [(TRAIN_ID, train)]
    if val:
        datasets.append((VAL_ID, val))
    else:
        print("No validation split: all qualified source episodes go to training.")
    for repo_id, _ in datasets:
        if (HF_LEROBOT_HOME / repo_id).exists():
            parser.error(f"dataset already exists: {HF_LEROBOT_HOME / repo_id}; use a fresh HF_LEROBOT_HOME")
    for repo_id, episodes in datasets:
        print(f"{repo_id}: {len(episodes)} source episodes")
        write_dataset(LeRobotDataset, repo_id, HF_LEROBOT_HOME / repo_id, episodes, args.fps)


if __name__ == "__main__":
    main()
