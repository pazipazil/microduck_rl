#!/usr/bin/env python3
"""Reproduce the 11748 continuation experiments.

  uv run --no-sync python scripts/duckemw_peak_experiment.py train heading-weak
  uv run --no-sync python scripts/duckemw_peak_experiment.py bench heading-weak CHECKPOINT

Run duckemw_running.py setup first to install the pinned simulation sources.
Pass additional train or bench arguments after the variant to override defaults.
"""

import argparse
import hashlib
import os
import sys

import duckemw_running

FRONTIER_FILENAME = "hannes-11748.pt"
FRONTIER_SHA256 = "1e79df200d8bb19b139ee1e74e6910c62434d57e792f632b66b10a73266894eb"
REFERENCE_RUN = "reference-hannes-11748"
REFERENCE_FILENAME = "model_11748.pt"
VARIANTS = ("reference", "control", "narrow", "smoothness", "heading", "heading-weak")


def frontier_checkpoint():
    path = duckemw_running.CACHE / FRONTIER_FILENAME
    if not path.is_file():
        url = (
            "https://huggingface.co/HannesVonEssen/microduck-running/resolve/"
            f"{duckemw_running.HANNES_REVISION}/lineage/iteration-11748/checkpoint.pt"
        )
        data = duckemw_running.download(url)
        if hashlib.sha256(data).hexdigest() != FRONTIER_SHA256:
            raise RuntimeError("Hannes 11748 checkpoint SHA-256 mismatch")
        duckemw_running.save(path, data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != FRONTIER_SHA256:
        raise RuntimeError(f"Unexpected content in {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "bench"))
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "train" and args.variant == "reference":
        parser.error("reference is the original checkpoint and supports bench only")
    heading = args.variant in ("heading", "heading-weak")
    os.environ.update({
        "MICRODUCK_RUNNING_TARGET_MAX_SPEED": "2.2",
        "MICRODUCK_RUNNING_SPEED_CAP": "2.4",
        "MICRODUCK_RUNNING_HIGH_SPEED_STAGE_INTERVAL": "750",
        "MICRODUCK_RUNNING_FORWARD_PROGRESS_WEIGHT": "5.0",
        "MICRODUCK_RUNNING_CURRICULUM_START_ITERATION": "0",
        "MICRODUCK_RUNNING_ENABLE_SYMMETRY": "0",
        "MICRODUCK_RUNNING_ENABLE_HEADING_FEEDBACK": "1" if heading else "0",
        "MICRODUCK_RUNNING_ACTION_RATE_WEIGHT": "-0.08" if args.variant == "smoothness" else "-0.10",
    })
    defaults = []
    if args.mode == "train":
        checkpoint = frontier_checkpoint()
        reference = (
            duckemw_running.ROOT / "logs" / "rsl_rl" / "running" / REFERENCE_RUN / REFERENCE_FILENAME
        )
        reference.parent.mkdir(parents=True, exist_ok=True)
        if not reference.exists() and not reference.is_symlink():
            reference.symlink_to(checkpoint)
        if reference.resolve() != checkpoint:
            raise RuntimeError(f"Unexpected checkpoint link at {reference}")
        defaults = [
            "--agent.resume", "True", "--agent.load-run", f"^{REFERENCE_RUN}$",
            "--agent.load-checkpoint", r"^model_11748\.pt$",
            "--env.scene.num-envs", "128", "--agent.max-iterations", "80",
            "--agent.save-interval", "40", "--agent.seed", "42",
            "--agent.logger", "tensorboard", "--agent.run-name", f"peak11748-{args.variant}",
        ]
        if args.variant == "narrow":
            defaults.extend(("--env.curriculum.running-speed-range.params.speed-stages.13.min-speed", "2.0"))
        elif args.variant == "heading-weak":
            defaults.extend(("--env.commands.twist.heading-error-clip", "0.15"))
    else:
        if args.variant == "reference":
            defaults.append(str(frontier_checkpoint()))
        defaults.extend(("--speeds", "2.2", "--num-envs", "512", "--seed", "123"))
        if args.variant == "heading-weak":
            defaults.extend(("--heading-error-clip", "0.15"))
    sys.argv[1:] = [args.mode, *defaults, *args.args]
    duckemw_running.main()


if __name__ == "__main__":
    main()
