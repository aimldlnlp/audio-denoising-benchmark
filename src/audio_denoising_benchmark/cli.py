"""Command-line interface for the benchmark pipeline."""

from __future__ import annotations

import argparse

from audio_denoising_benchmark.config import load_config
from audio_denoising_benchmark.pipeline.stages import evaluate_stage, export_stage, full_stage, generate_stage, run_stage


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(
        prog="audio-denoising-benchmark",
        description="Comparative audio denoising benchmark under realistic recording conditions.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command_name, help_text in (
        ("generate", "Generate reference and degraded recordings."),
        ("run", "Run all configured denoising methods."),
        ("evaluate", "Compute objective metrics and ranking tables."),
        ("export", "Export plots, GIFs, and MP4 demos."),
        ("full", "Run the complete benchmark pipeline."),
    ):
        subparser = subparsers.add_parser(command_name, help=help_text)
        subparser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
        subparser.add_argument("--force", action="store_true", help="Rebuild artifacts even if they already exist.")
    return parser


def main() -> None:
    """CLI entrypoint."""

    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    command_map = {
        "generate": generate_stage,
        "run": run_stage,
        "evaluate": evaluate_stage,
        "export": export_stage,
        "full": full_stage,
    }
    command_map[args.command](config, force=args.force)


if __name__ == "__main__":
    main()
