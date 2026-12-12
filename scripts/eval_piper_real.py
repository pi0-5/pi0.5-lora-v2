"""Compare a checkpoint's predictions with held-out Piper demonstrations."""

import argparse
from pathlib import Path

import numpy as np

from convert_piper_real import read_image, split_episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--holdout-per-task", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    if args.holdout_per_task == 0:
        parser.error("No held-out episodes when --holdout-per-task is 0. Skip this evaluation step.")
    if args.holdout_per_task < 0:
        parser.error("--holdout-per-task must be positive for held-out evaluation")
    if not args.checkpoint.is_dir():
        parser.error("checkpoint must be a saved step directory")

    from openpi.policies import policy_config
    from openpi.training import config

    _, held_out = split_episodes(args.raw_dir, args.fps, args.holdout_per_task, args.seed)
    cfg = config.get_config("pi05_piper_real_lora")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    horizon = cfg.model.action_horizon
    by_task = {}
    for folder, task, segments in held_out:
        episode_errors = []
        for segment in segments:
            for start in range(0, len(segment) - horizon, horizon):
                image_path, state = segment[start]
                target = np.stack([sample[1] for sample in segment[start + 1 : start + horizon + 1]])
                prediction = policy.infer(
                    {"observation/wrist_image": read_image(image_path), "observation/state": state, "prompt": task}
                )["actions"]
                if prediction.shape != target.shape or not np.isfinite(prediction).all():
                    raise ValueError(f"{folder}: invalid checkpoint prediction")
                error = np.abs(prediction - target)
                episode_errors.append((error[:, :6].mean(), error[:, 6].mean()))
        by_task.setdefault(task, []).append(np.mean(episode_errors, axis=0))
    for task, errors in by_task.items():
        joints, gripper = np.mean(errors, axis=0)
        print(f"{task} | {len(errors)} episodes | joint MAE {np.degrees(joints):.3f} deg | gripper MAE {gripper * 1000:.3f} mm")


if __name__ == "__main__":
    main()
