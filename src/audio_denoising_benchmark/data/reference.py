"""Reference recording construction."""

from __future__ import annotations

from typing import Final

import numpy as np
from scipy import signal

from audio_denoising_benchmark.utils.audio import peak_normalize


ARCHETYPE_PROFILES: Final[dict[str, dict[str, float]]] = {
    "spoken_brief": {
        "f0": 132.0,
        "voiced_ratio": 0.86,
        "segment_min": 0.16,
        "segment_max": 0.34,
        "pause_min": 0.04,
        "pause_max": 0.14,
        "bed_level": 0.05,
    },
    "field_report": {
        "f0": 156.0,
        "voiced_ratio": 0.78,
        "segment_min": 0.18,
        "segment_max": 0.40,
        "pause_min": 0.05,
        "pause_max": 0.18,
        "bed_level": 0.08,
    },
    "acoustic_scene": {
        "f0": 118.0,
        "voiced_ratio": 0.70,
        "segment_min": 0.20,
        "segment_max": 0.48,
        "pause_min": 0.03,
        "pause_max": 0.12,
        "bed_level": 0.12,
    },
}

FORMANT_PROFILES: Final[dict[str, list[tuple[float, float, float]]]] = {
    "spoken_brief": [(620.0, 120.0, 1.00), (1450.0, 180.0, 0.70), (2550.0, 240.0, 0.42)],
    "field_report": [(540.0, 140.0, 0.90), (1320.0, 180.0, 0.78), (2350.0, 240.0, 0.50)],
    "acoustic_scene": [(480.0, 170.0, 0.85), (1100.0, 210.0, 0.66), (2200.0, 320.0, 0.56)],
}


def _smooth_curve(length: int, rng: np.random.Generator, base: float, span: float, points: int = 6) -> np.ndarray:
    grid = np.linspace(0, 1, points)
    values = base + span * rng.uniform(-1.0, 1.0, size=points)
    return np.interp(np.linspace(0, 1, length), grid, values).astype(np.float32)


def _raised_envelope(length: int, attack_ratio: float, release_ratio: float) -> np.ndarray:
    attack = max(1, int(length * attack_ratio))
    release = max(1, int(length * release_ratio))
    sustain = max(0, length - attack - release)
    attack_curve = np.sin(np.linspace(0, np.pi / 2, attack, endpoint=False)) ** 2
    sustain_curve = np.ones(sustain, dtype=np.float32)
    release_curve = np.cos(np.linspace(0, np.pi / 2, release)) ** 2
    return np.concatenate([attack_curve, sustain_curve, release_curve]).astype(np.float32)[:length]


def _bandpass(signal_in: np.ndarray, sample_rate: int, center_hz: float, bandwidth_hz: float) -> np.ndarray:
    nyquist = sample_rate * 0.5
    low = max(40.0, center_hz - bandwidth_hz * 0.5)
    high = min(nyquist * 0.97, center_hz + bandwidth_hz * 0.5)
    if high <= low:
        return signal_in
    b, a = signal.butter(2, [low / nyquist, high / nyquist], btype="band")
    return signal.lfilter(b, a, signal_in).astype(np.float32)


def _voiced_source(length: int, sample_rate: int, base_f0: float, rng: np.random.Generator) -> np.ndarray:
    time_axis = np.arange(length, dtype=np.float32) / float(sample_rate)
    contour = _smooth_curve(length, rng, base_f0, base_f0 * 0.22)
    vibrato = 2.5 * np.sin(2.0 * np.pi * (4.0 + rng.uniform(0.0, 1.0)) * time_axis + rng.uniform(0.0, 2.0 * np.pi))
    f0 = np.clip(contour + vibrato, 70.0, 280.0)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sample_rate)
    harmonic_count = int(rng.integers(9, 15))
    voiced = np.zeros(length, dtype=np.float32)
    spectral_tilt = rng.uniform(1.0, 1.3)
    for harmonic_index in range(1, harmonic_count + 1):
        amplitude = 1.0 / (harmonic_index ** spectral_tilt)
        voiced += amplitude * np.sin(harmonic_index * phase + rng.uniform(0.0, 2.0 * np.pi))
    return voiced / (np.max(np.abs(voiced)) + 1e-8)


def _unvoiced_source(length: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=length).astype(np.float32)
    b, a = signal.butter(2, 1500.0 / (sample_rate * 0.5), btype="high")
    shaped = signal.lfilter(b, a, white).astype(np.float32)
    return shaped / (np.max(np.abs(shaped)) + 1e-8)


def _resonant_bed(length: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=length).astype(np.float32)
    b, a = signal.butter(2, [120.0 / (sample_rate * 0.5), 1600.0 / (sample_rate * 0.5)], btype="band")
    band = signal.lfilter(b, a, white).astype(np.float32)
    mod = 0.6 + 0.4 * np.sin(2.0 * np.pi * rng.uniform(0.2, 0.6) * np.arange(length) / sample_rate + rng.uniform(0.0, 2.0 * np.pi))
    return band * mod.astype(np.float32)


def _transient_texture(length: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    clicks = np.zeros(length, dtype=np.float32)
    event_count = int(rng.integers(2, 6))
    for _ in range(event_count):
        index = int(rng.integers(0, max(length - 1, 1)))
        decay_length = min(length - index, int(sample_rate * rng.uniform(0.01, 0.04)))
        if decay_length <= 1:
            continue
        burst = rng.uniform(0.1, 0.25) * np.exp(-np.linspace(0.0, 5.5, decay_length)).astype(np.float32)
        burst *= rng.choice([-1.0, 1.0])
        clicks[index : index + decay_length] += burst
    return clicks


def _segment_formants(archetype: str, rng: np.random.Generator) -> list[tuple[float, float, float]]:
    formants = []
    for center, bandwidth, weight in FORMANT_PROFILES[archetype]:
        formants.append((center + rng.uniform(-60.0, 60.0), bandwidth * rng.uniform(0.9, 1.2), weight))
    return formants


def _generate_segment(archetype: str, duration: float, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    length = max(1, int(duration * sample_rate))
    profile = ARCHETYPE_PROFILES[archetype]
    voiced = _voiced_source(length, sample_rate, profile["f0"] * rng.uniform(0.88, 1.12), rng)
    unvoiced = _unvoiced_source(length, sample_rate, rng)
    source = profile["voiced_ratio"] * voiced + (1.0 - profile["voiced_ratio"]) * unvoiced

    shaped = np.zeros(length, dtype=np.float32)
    for center_hz, bandwidth_hz, weight in _segment_formants(archetype, rng):
        shaped += weight * _bandpass(source, sample_rate, center_hz, bandwidth_hz)

    envelope = _raised_envelope(length, attack_ratio=0.12, release_ratio=0.22)
    plosive = np.zeros(length, dtype=np.float32)
    transient_length = min(length, int(sample_rate * rng.uniform(0.01, 0.03)))
    if transient_length > 2:
        plosive[:transient_length] = rng.uniform(0.08, 0.18) * np.exp(-np.linspace(0.0, 8.0, transient_length))

    shaped += 0.25 * _transient_texture(length, sample_rate, rng)
    segment_audio = (shaped + plosive) * envelope
    return segment_audio.astype(np.float32)


def generate_reference_clip(archetype: str, duration_seconds: float, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Construct a reference recording with phrase-like temporal structure."""

    if archetype not in ARCHETYPE_PROFILES:
        raise KeyError(f"Unsupported archetype: {archetype}")

    length = max(1, int(duration_seconds * sample_rate))
    audio = np.zeros(length, dtype=np.float32)
    profile = ARCHETYPE_PROFILES[archetype]
    cursor = 0
    while cursor < length:
        cursor += int(rng.uniform(profile["pause_min"], profile["pause_max"]) * sample_rate)
        if cursor >= length:
            break
        segment_duration = rng.uniform(profile["segment_min"], profile["segment_max"])
        segment_audio = _generate_segment(archetype, segment_duration, sample_rate, rng)
        end = min(length, cursor + len(segment_audio))
        audio[cursor:end] += segment_audio[: end - cursor]
        cursor = end

    bed = profile["bed_level"] * _resonant_bed(length, sample_rate, rng)
    audio += bed.astype(np.float32)

    if archetype == "acoustic_scene":
        audio += 0.18 * _transient_texture(length, sample_rate, rng)

    b, a = signal.butter(2, [90.0 / (sample_rate * 0.5), 4800.0 / (sample_rate * 0.5)], btype="band")
    audio = signal.filtfilt(b, a, audio).astype(np.float32)
    long_envelope = 0.88 + 0.12 * np.sin(2.0 * np.pi * rng.uniform(0.12, 0.26) * np.arange(length) / sample_rate)
    audio *= long_envelope.astype(np.float32)
    return peak_normalize(audio, peak=0.92)
