#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python -m audio_denoising_benchmark.cli full --config configs/fast_dev.yaml
