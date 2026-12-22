# Author: Rajib Dash
"""`llm-isac` command line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--env", default="configs/sim_env_nominal.yaml", help="training environment")
    common.add_argument("--unseen", default="configs/sim_env_unseen_shifts.yaml",
                        help="unseen test scenarios")
    common.add_argument("--train", default="configs/train_poc.yaml", help="training configuration")
    common.add_argument("--waveform", choices=("ofdm", "otfs"),
                        help="override the waveform of the environment")
    common.add_argument("--outputs", type=Path, default=Path("outputs"), help="output directory")
    common.add_argument("--threads", type=int, help="PyTorch CPU threads")

    parser = argparse.ArgumentParser(prog="llm-isac", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("simulate", "simulate one batch and report classical receiver performance"),
        ("pretrain", "stage 1: masked DDS pre-training of the encoder"),
        ("align", "stage 2: train fusion, projector, LoRA and heads"),
        ("baseline", "train the conventional DL baselines"),
        ("evaluate", "benchmark all methods on seen and unseen environments"),
        ("plot", "draw figures from the benchmark report"),
        ("run-all", "pretrain, align, baseline, evaluate, plot"),
    ):
        command = sub.add_parser(name, parents=[common], help=text)
        if name == "simulate":
            command.add_argument("--frames", type=int, default=256)
        if name in ("evaluate", "run-all"):
            command.add_argument("--agent-llm", metavar="MODEL",
                                 help="instruction-tuned Hugging Face model for the slow-loop "
                                      "agent (default: built-in rules)")
    return parser


def _simulate(env, frames: int) -> None:
    from .evaluation.benchmark_zero_shot import CLASSICAL, evaluate
    from .data import FrameSource

    source = FrameSource(env)
    shape = source.batch(1, 0).raw["cube"].shape[1:]
    print(json.dumps({
        "waveform": source.config.waveform, "cube_shape": list(shape),
        "range_resolution_m": round(source.config.range_resolution_m, 2),
        "velocity_resolution_mps": round(source.config.velocity_resolution_mps, 2),
        **evaluate(env, {}, frames, min(frames, 64))[CLASSICAL],
    }, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    import torch

    from .config import load_environment, load_scenarios, load_yaml

    if args.threads:
        torch.set_num_threads(args.threads)
    env, config = load_environment(args.env, args.waveform), load_yaml(args.train)
    waveform = env.sim["waveform"]
    checkpoints = args.outputs / "checkpoints" / waveform
    figures = args.outputs / "figures" / waveform
    results = args.outputs / "results" / f"{waveform}.json"
    command = args.command

    if command == "simulate":
        _simulate(env, args.frames)
    if command in ("pretrain", "run-all"):
        from .training import stage1_pretrain_dds
        stage1_pretrain_dds.run(env, config, checkpoints)
    if command in ("align", "run-all"):
        from .training import stage2_align_projector
        stage2_align_projector.run(env, config, checkpoints)
    if command in ("baseline", "run-all"):
        from .training import train_baseline_dl
        train_baseline_dl.run(env, config, checkpoints)
    if command in ("evaluate", "run-all"):
        from .agents.semantic_isac_agent import SemanticISACAgent, huggingface_generator
        from .evaluation import benchmark_zero_shot
        llm = huggingface_generator(args.agent_llm) if args.agent_llm else None
        benchmark_zero_shot.run(env, load_scenarios(args.unseen, waveform), config, checkpoints,
                                results, SemanticISACAgent(llm))
        print(f"wrote {results}")
    if command in ("plot", "run-all"):
        from .evaluation import plot_results
        for path in plot_results.plot_all(results, env, figures):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
