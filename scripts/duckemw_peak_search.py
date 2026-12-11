#!/usr/bin/env python3
"""Search small changes to the running actor's output layer using the speed benchmark."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp

import duckemw_running


@dataclass(frozen=True)
class Candidate:
    index: int
    noise_seed: int
    scale: float


@dataclass(frozen=True)
class Score:
    p99: float
    window_peak: float
    mean_speed: float
    completed: int

    def as_json(self):
        return {key: value if math.isfinite(value) else None for key, value in asdict(self).items()}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--from-results", type=Path, help="Reuse a previous screening report")
    parser.add_argument("--candidates", type=int, default=48)
    parser.add_argument("--screen-envs", type=int, default=128)
    parser.add_argument("--confirm-envs", type=int, default=512)
    parser.add_argument("--finalists", type=int, default=5)
    parser.add_argument("--screen-seed", type=int, default=123)
    parser.add_argument("--confirm-seeds", type=int, nargs="+", default=[456, 789])
    parser.add_argument("--search-seed", type=int, default=42)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.005, 0.01, 0.02])
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.from_results is not None and not args.from_results.is_file():
        parser.error(f"screening report not found: {args.from_results}")
    if min(args.candidates, args.finalists, args.screen_envs, args.confirm_envs) < 1:
        parser.error("candidate counts and environment counts must be positive")
    if len(set([args.screen_seed, *args.confirm_seeds])) != len(args.confirm_seeds) + 1:
        parser.error("screening and confirmation seeds must all be distinct")
    if any(not math.isfinite(scale) or scale <= 0 for scale in args.scales):
        parser.error("perturbation scales must be positive and finite")
    return args


def search(args, output):
    import torch
    from torch import nn

    from basic_run_bench import build_env, measure
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    task = duckemw_running.TASK
    agent = load_rl_cfg(task)
    device = "cuda:0"

    def evaluate(num_envs, seed, candidates):
        env = build_env(num_envs, seed, device, task, heading_error_clip=0.15)
        wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        try:
            runner = load_runner_cls(task)(wrapper, asdict(agent), device=device)
            runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
            policy = runner.get_inference_policy(device=device)
            output_layer = [module for module in policy.mlp.modules() if isinstance(module, nn.Linear)][-1]
            original = [(param, param.detach().clone()) for param in output_layer.parameters()]
            noise_reference = output_layer.weight.square().mean().sqrt().item()

            def apply(candidate):
                with torch.no_grad():
                    rng = torch.Generator(device=device).manual_seed(candidate.noise_seed)
                    for param, initial in original:
                        noise = torch.randn(initial.shape, device=device, dtype=initial.dtype, generator=rng)
                        param.copy_(initial + candidate.scale * noise_reference * noise)

            def score(label):
                result = measure(env, wrapper, policy, 2.2, seed)
                entry = Score(p99=result[8], window_peak=result[9], mean_speed=result[4], completed=result[6])
                print(f"seed={seed} envs={num_envs} {label} {asdict(entry)}", flush=True)
                return entry

            baseline = score("baseline")
            if not all(math.isfinite(value) for value in asdict(baseline).values()):
                raise RuntimeError(f"Baseline has no valid speed data for seed {seed}")
            scored = {}
            for candidate in candidates:
                apply(candidate)
                scored[candidate] = score(f"candidate={candidate.index} scale={candidate.scale:g}")
            actor_states = {}
            if num_envs == args.confirm_envs and seed == args.confirm_seeds[-1]:
                for candidate in candidates:
                    apply(candidate)
                    actor_states[candidate] = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            return baseline, scored, actor_states
        finally:
            wrapper.close()

    previous_finalists = set()
    if args.from_results is None:
        candidates = [
            Candidate(index + 1, args.search_seed + index // 2,
                      args.scales[(index // 2) % len(args.scales)] * (1 if index % 2 == 0 else -1))
            for index in range(args.candidates)
        ]
        screen_base, screened, _ = evaluate(args.screen_envs, args.screen_seed, candidates)
        screen_baseline = screen_base.as_json()
        screen = [{"candidate": asdict(c), "score": s.as_json()} for c, s in screened.items()]
    else:
        previous = json.loads(args.from_results.read_text())
        if Path(previous["checkpoint"]).resolve() != args.checkpoint.resolve():
            raise ValueError("The checkpoint must match the previous screening report")
        if previous["options"]["screen_seed"] in args.confirm_seeds:
            raise ValueError("Confirmation seeds must differ from the original screening seed")
        screen_baseline = previous["screen_baseline"]
        screen = previous["screen"]
        previous_finalists = {
            int(index) for result in previous["confirmation"] for index in result["scores"]
        }
    finalists = sorted(
        (row for row in screen if row["score"]["p99"] is not None),
        key=lambda row: row["score"]["p99"],
        reverse=True,
    )
    finalists = [
        Candidate(**row["candidate"]) for position, row in enumerate(finalists)
        if position < args.finalists or row["candidate"]["index"] in previous_finalists
    ]
    confirmation = []
    for seed in args.confirm_seeds:
        baseline, scores, actor_states = evaluate(args.confirm_envs, seed, finalists)
        confirmation.append((seed, baseline, scores))
    def p99_gain(candidate):
        gains = [scores[candidate].p99 - base.p99 for _, base, scores in confirmation]
        return sum(gains) / len(gains) if all(math.isfinite(gain) for gain in gains) else -math.inf

    winner = max(finalists, key=p99_gain, default=None)
    if winner is not None and p99_gain(winner) <= 0:
        winner = None
    report = {
        "checkpoint": str(args.checkpoint),
        "options": {key: value for key, value in vars(args).items() if key not in ("checkpoint", "from_results")},
        "screen_source": str(args.from_results) if args.from_results else None,
        "selection_metric": "mean_confirmation_body_forward_peak_p99",
        "screen_baseline": screen_baseline,
        "screen": screen,
        "confirmation": [
            {"seed": seed, "baseline": base.as_json(), "scores": {c.index: s.as_json() for c, s in scores.items()}}
            for seed, base, scores in confirmation
        ],
        "winner": winner.index if winner else None,
    }
    if winner is not None:
        parent = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        torch.save(
            {"actor_state_dict": actor_states[winner], "iter": parent["iter"], "infos": parent.get("infos")},
            output / "winner.pt",
        )
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"winner={report['winner']} results={output / 'results.json'}", flush=True)


def main():
    args = parse_args()
    os.environ.update({
        "MICRODUCK_RUNNING_ENABLE_HEADING_FEEDBACK": "1",
        "MICRODUCK_RUNNING_TARGET_MAX_SPEED": "2.2",
        "MICRODUCK_RUNNING_SPEED_CAP": "2.4",
    })
    duckemw_running.select_reference()
    root = duckemw_running.ROOT / "logs" / "rsl_rl" / "running"
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="peak-search-", dir=root))
    print(f"results_dir={output}", flush=True)
    search(args, output)


if __name__ == "__main__":
    main()
