# Comparative Audio Denoising Benchmark Under Realistic Recording Conditions

This repository packages benchmark curation, denoising, objective evaluation, and export-quality reporting into one reproducible Python CLI workflow. It is designed as a portfolio-grade engineering project for comparing restoration methods under controlled recording degradation conditions.

Short portfolio summary:

> Built a production-style audio restoration benchmark with controlled noise conditions, six denoising methods, objective ranking metrics, and automated export of WAV, PNG, GIF, MP4, CSV, JSON, and Markdown reports.

## Why This Project Exists

Audio denoising systems are often presented with isolated clips, informal listening examples, or narrow metric snapshots. That makes it difficult to reason about tradeoffs between noise suppression and signal preservation across different interference types.

This project addresses that gap with a controlled, reference-based benchmark that:

- generates rich reference recordings with phrase-like temporal structure
- degrades them under realistic interference scenarios
- restores them with a consistent method API
- scores every restoration against the reference
- exports figures and media suitable for GitHub, LinkedIn, or engineering review

The result is a benchmark that behaves like a real evaluation package rather than a loose collection of scripts.

## Project Highlights

- End-to-end CLI pipeline for `generate`, `run`, `evaluate`, `export`, and `full`
- Deterministic benchmark generation with fixed seeds and manifest files
- Multiple realistic degradation conditions with severity and SNR control
- Six denoising methods behind a shared interface
- Objective ranking with scenario-level breakdowns and a documented composite score
- Professional media export: PNG, GIF, MP4, WAV, CSV, JSON, and Markdown
- CPU-friendly implementation with optional GPU-ready positioning for future ML extensions
- Paper-ish visualization style using `DejaVu Serif` on a white background

## Visual Overview

Representative assets below are mirrored from a real `full_benchmark` run into `examples/readme_assets/` so the README shows actual pipeline outputs.

<p align="center">
  <img src="examples/readme_assets/png/aggregate-ranking-summary.png" width="32%" alt="Ranking summary plot"/>
  <img src="examples/readme_assets/png/aggregate-scenario-method-heatmap.png" width="32%" alt="Scenario by method heatmap"/>
  <img src="examples/readme_assets/png/aggregate-method-metrics.png" width="32%" alt="Metric comparison by method"/>
</p>

<p align="center">
  <img src="examples/readme_assets/png/aggregate-failure-case.png" width="70%" alt="Failure case analysis figure"/>
</p>

## Problem Motivation

Noise suppression alone is not enough. A denoiser that aggressively removes broadband interference can still fail if it collapses transients, shifts spectral balance, or distorts phrase structure. For practical restoration work, the interesting question is not only "how much noise was removed?" but also "what happened to the signal that mattered?"

This benchmark is built around that tradeoff. It compares denoising methods using both suppression-oriented and preservation-oriented metrics, then exports qualitative media so the numbers can be inspected against waveform and spectrogram behavior.

## Benchmark Design

### Reference recordings

Reference clips are generated programmatically but designed to behave like realistic, structured recordings instead of simple tone examples. The generator combines:

- harmonic stacks with time-varying pitch
- formant-shaped filtering
- transient accents and plosive-like events
- pauses and phrase segmentation
- band-limited components with evolving envelopes
- multiple recording archetypes with distinct dynamics

Included archetypes:

- `spoken_brief`
- `field_report`
- `acoustic_scene`

Every clip is stored with metadata:

- `clip_id`
- `reference_id`
- `scenario`
- `severity`
- `target_snr_db`
- `duration_seconds`
- `sample_rate`
- `tags`
- focus-window metadata used by GIF and MP4 exports

### Controlled degradation conditions

Each reference recording is degraded under realistic interference scenarios:

- broadband background contamination
- electrical hum with harmonics
- impulsive clicks and short transients
- non-stationary burst interference
- mixed-condition field degradation

Every scenario is evaluated across multiple severity levels and SNR targets.

### Run profiles

- `fast_dev`: short, low-cost run for sanity checking
- `default`: balanced benchmark profile
- `full_benchmark`: broader coverage with all visual export stages enabled

## Noise Conditions

| Scenario | Description | Typical challenge |
| --- | --- | --- |
| `broadband_room` | Band-limited ambient contamination with modulation | Noise removal without dulling the signal |
| `electrical_hum` | 50/60 Hz hum with harmonics and residual hiss | Narrowband suppression with minimal collateral damage |
| `impulsive_clicks` | Sparse clicks and short resonant transients | Removing bursts without flattening attack content |
| `burst_interference` | Localized non-stationary contamination | Handling time-varying events without musical artifacts |
| `mixed_field` | Combined ambient, hum, clicks, and bursts | Performance under compound degradation |

## Denoising Methods

All denoisers use a common API and can be swapped into the pipeline without changing evaluation or export logic.

| Method | Category | Main idea | Strength |
| --- | --- | --- | --- |
| `passthrough` | Baseline | No processing | Reference point for preservation |
| `moving_average` | Baseline | Time-domain smoothing | Simple suppression of high-frequency roughness |
| `notch_hum` | Targeted DSP | Harmonic notch filtering | Strong on electrical hum |
| `wiener` | Classical DSP | Wiener-style spectral filtering | General-purpose noise reduction baseline |
| `spectral_subtraction` | Classical DSP | Noise estimate with spectral subtraction | Lightweight broadband suppression |
| `spectral_gate` | Classical DSP | Adaptive spectral masking | Conservative attenuation with shared API |

## Evaluation Metrics

Each restoration is compared directly against the reference target.

| Metric | Purpose |
| --- | --- |
| `snr_db` | Final output SNR |
| `snr_improvement_db` | Improvement over the degraded recording |
| `rmse` | Sample-domain restoration error |
| `log_spectral_distance` | Spectral deviation from the reference |
| `segmental_energy_error_db` | Frame-wise energy preservation |
| `spectral_centroid_shift_hz` | Spectral balance preservation proxy |

Composite ranking score:

```text
score = 100 * (
  0.35 * snr_term +
  0.25 * lsd_term +
  0.15 * rmse_term +
  0.15 * energy_term +
  0.10 * centroid_term
)
```

Higher composite score indicates better overall suppression and preservation balance.

## Example Results

From the current `full_benchmark` export:

- top overall method: `notch_hum` with a composite score of `54.15`
- strongest scenario-specific performance: `notch_hum` on `electrical_hum` with `71.17`
- best methods by scenario:
  - `broadband_room`: `passthrough`
  - `burst_interference`: `passthrough`
  - `electrical_hum`: `notch_hum`
  - `impulsive_clicks`: `passthrough`
  - `mixed_field`: `notch_hum`

That result is intentionally informative: targeted hum suppression clearly helps in the right condition, while several broad-spectrum baselines still struggle to beat the preservation profile of `passthrough` on more difficult non-stationary scenarios.

## Visual Gallery

### Aggregate Benchmark Figures

<p align="center">
  <img src="examples/readme_assets/png/aggregate-ranking-summary.png" width="32%" alt="Composite ranking summary"/>
  <img src="examples/readme_assets/png/aggregate-scenario-method-heatmap.png" width="32%" alt="Scenario by method heatmap"/>
  <img src="examples/readme_assets/png/aggregate-method-metrics.png" width="32%" alt="Method metric comparison"/>
</p>

These figures answer different questions:

- ranking summary: who wins overall
- heatmap: where each method succeeds or fails
- metric comparison: which gains come from suppression and which come from preservation tradeoffs

### Case Study: Electrical Hum Suppression

<p align="center">
  <img src="examples/readme_assets/png/case-hum-waveform.png" width="32%" alt="Electrical hum waveform comparison"/>
  <img src="examples/readme_assets/png/case-hum-spectrogram.png" width="32%" alt="Electrical hum spectrogram comparison"/>
  <img src="examples/readme_assets/png/case-hum-psd.png" width="32%" alt="Electrical hum PSD comparison"/>
</p>

<p align="center">
  <img src="examples/readme_assets/gif/case-hum-animated-spectrogram.gif" width="64%" alt="Electrical hum animated spectrogram"/>
</p>

MP4 demo: [case-hum-demo.mp4](examples/readme_assets/mp4/case-hum-demo.mp4)

### Case Study: Mixed-Condition Field Degradation

<p align="center">
  <img src="examples/readme_assets/png/case-mixed-waveform.png" width="32%" alt="Mixed field waveform comparison"/>
  <img src="examples/readme_assets/png/case-mixed-spectrogram.png" width="32%" alt="Mixed field spectrogram comparison"/>
  <img src="examples/readme_assets/png/case-mixed-psd.png" width="32%" alt="Mixed field PSD comparison"/>
</p>

<p align="center">
  <img src="examples/readme_assets/gif/case-mixed-animated-spectrogram.gif" width="48%" alt="Mixed field animated spectrogram"/>
  <img src="examples/readme_assets/gif/case-mixed-scrolling-overlay.gif" width="48%" alt="Mixed field scrolling overlay"/>
</p>

MP4 demo: [case-mixed-demo.mp4](examples/readme_assets/mp4/case-mixed-demo.mp4)

### Case Study: Impulsive Click Contamination

<p align="center">
  <img src="examples/readme_assets/png/case-impulsive-waveform.png" width="32%" alt="Impulsive clicks waveform comparison"/>
  <img src="examples/readme_assets/png/case-impulsive-spectrogram.png" width="32%" alt="Impulsive clicks spectrogram comparison"/>
  <img src="examples/readme_assets/png/case-impulsive-psd.png" width="32%" alt="Impulsive clicks PSD comparison"/>
</p>

<p align="center">
  <img src="examples/readme_assets/gif/case-impulsive-animated-spectrogram.gif" width="64%" alt="Impulsive clicks animated spectrogram"/>
</p>

MP4 demo: [case-impulsive-demo.mp4](examples/readme_assets/mp4/case-impulsive-demo.mp4)

### Case Study: Broadband Room Contamination

<p align="center">
  <img src="examples/readme_assets/png/case-broadband-waveform.png" width="48%" alt="Broadband room waveform comparison"/>
  <img src="examples/readme_assets/png/case-broadband-spectrogram.png" width="48%" alt="Broadband room spectrogram comparison"/>
</p>

MP4 demo: [case-broadband-demo.mp4](examples/readme_assets/mp4/case-broadband-demo.mp4)

### Failure Case Figure

<p align="center">
  <img src="examples/readme_assets/png/aggregate-failure-case.png" width="72%" alt="Failure case analysis"/>
</p>

The failure-case export is useful when a method improves one metric while damaging another. It keeps the benchmark honest by showing where restoration pressure becomes over-processing.

## Outputs

Each run creates a structured artifact package under `outputs/<run_name>/`.

### Audio artifacts

- `benchmark/reference/`: reference target audio
- `benchmark/degraded/`: before denoising
- `restored/<method>/`: after denoising for each method

### Evaluation artifacts

- `evaluation/metrics_detailed.csv`
- `evaluation/summary_by_method.csv`
- `evaluation/summary_by_scenario_method.csv`
- `evaluation/ranking.csv`
- `evaluation/best_per_scenario.csv`

### Media artifacts

- `exports/png/`: static figures
- `exports/gif/`: animated spectrogram and scrolling views
- `exports/mp4/`: portfolio-ready demo videos

### Reporting artifacts

- `report.md`
- `report.json`
- `benchmark/metadata/*.json`
- `benchmark/metadata/*.csv`
- `logs/`

## How to Run

### 1. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

Ubuntu package recommended for MP4 export:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

### 2. Fast verification run

```bash
python -m audio_denoising_benchmark.cli full --config configs/fast_dev.yaml
```

or

```bash
make run-fast
```

### 3. Full benchmark run

```bash
python -m audio_denoising_benchmark.cli full --config configs/full_benchmark.yaml
```

or

```bash
make run-full
```

### 4. Stage-by-stage execution

```bash
python -m audio_denoising_benchmark.cli generate --config configs/default.yaml
python -m audio_denoising_benchmark.cli run --config configs/default.yaml
python -m audio_denoising_benchmark.cli evaluate --config configs/default.yaml
python -m audio_denoising_benchmark.cli export --config configs/default.yaml
```

### 5. Testing

```bash
make test
```

## Result Interpretation

This benchmark is useful precisely because the ranking is not trivially one-sided.

- `notch_hum` dominates where the interference is narrowband and structured
- `passthrough` remains competitive in several scenarios because many broad-spectrum baselines still damage the signal more than they help
- low `log_spectral_distance` alone is not enough if energy or centroid preservation collapses
- failure-case figures are as important as top-ranked summaries

That makes the project suitable for both DSP discussion and ML systems positioning: it shows where classical baselines succeed, where they plateau, and where a stronger learned denoiser would be expected to add value.

## Reproducibility

The pipeline is designed to be stable across reruns.

- controlled random seeds
- configuration-driven generation
- consistent artifact naming
- manifest files for all major stages
- cache-aware rerun behavior
- deterministic export selection logic for showcased cases

## Repository Structure

```text
audio-denoising-benchmark/
  configs/
    default.yaml
    fast_dev.yaml
    full_benchmark.yaml
  examples/
    README.md
    readme_assets/
  outputs/
  scripts/
  src/audio_denoising_benchmark/
    cli.py
    config.py
    data/
    methods/
    evaluation/
    visualization/
    export/
    pipeline/
    utils/
  tests/
  README.md
  pyproject.toml
  requirements.txt
  Makefile
```

## Extensibility

The repository is structured to support future growth without breaking the current benchmark contract.

- Add a new method by implementing the shared denoiser interface and registering it.
- Extend degradation conditions through YAML config and scenario builders.
- Add new metrics without rewriting the export pipeline.
- Replace or augment the classical method set with lightweight neural denoisers later.
- Reuse the existing reporting and visualization stack for ML model comparisons.

## Future Improvements

- stronger non-stationary denoising baselines
- lightweight neural denoiser integration with CPU and GPU support
- perceptual metrics when environment constraints allow them
- multi-channel and spatial recording conditions
- richer packaging for listening studies and reviewer-facing demos

## CV / LinkedIn Summary

Built a reproducible audio denoising benchmark that generates controlled degraded recordings, runs multiple restoration methods, ranks them with reference-based metrics, and exports professional static and animated media for portfolio presentation.
