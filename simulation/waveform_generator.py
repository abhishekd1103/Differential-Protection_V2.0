"""
simulation/waveform_generator.py
=================================
Time-domain current waveform generation for dynamic simulation.

Includes:
  - Pure sinusoidal load currents
  - Inrush waveform (DC offset + decaying envelope + 2nd harmonic)
  - CT saturation (clipping/distortion model)
  - Internal fault step-change
  - Through-fault asymmetry
"""

import numpy as np


def generate_time_axis(duration_s: float = 0.20, fs: float = 5000.0):
    """Time array from 0 to duration at sampling frequency fs."""
    return np.arange(0, duration_s, 1.0 / fs)


def sinusoid(t: np.ndarray, magnitude: float, freq: float = 50.0,
             phase_deg: float = 0.0) -> np.ndarray:
    """Standard 50/60 Hz sinusoid with peak = magnitude."""
    return magnitude * np.sin(2 * np.pi * freq * t + np.deg2rad(phase_deg))


def inrush_waveform(t: np.ndarray, magnitude: float = 5.0,
                    freq: float = 50.0, h2_ratio: float = 0.35,
                    dc_decay_tau: float = 0.05) -> np.ndarray:
    """
    Realistic transformer inrush model:
      - DC offset that decays exponentially (time constant τ)
      - Fundamental at switch-on phase angle
      - Strong 2nd harmonic component
      - Asymmetric (one-polarity dominant) through DC envelope
    """
    dc = magnitude * np.exp(-t / max(dc_decay_tau, 1e-3))
    fund = 0.6 * magnitude * np.sin(2 * np.pi * freq * t - np.pi / 2)  # cosine-like
    h2 = h2_ratio * magnitude * np.sin(2 * np.pi * 2 * freq * t)
    return dc + fund + h2


def fault_waveform(t: np.ndarray, magnitude: float = 3.0,
                   freq: float = 50.0, fault_start: float = 0.04,
                   dc_offset: float = 0.0, dc_tau: float = 0.04) -> np.ndarray:
    """
    Fault waveform: load current before fault_start, fault current after,
    with optional DC offset (asymmetric fault).
    """
    pre_load = 1.0  # pu pre-fault load
    sig = pre_load * np.sin(2 * np.pi * freq * t)
    fault_mask = t >= fault_start
    dc = dc_offset * np.exp(-(t - fault_start) / max(dc_tau, 1e-3)) * fault_mask
    fault_sig = magnitude * np.sin(2 * np.pi * freq * t)
    sig = np.where(fault_mask, fault_sig + dc, sig)
    return sig


def apply_ct_saturation(waveform: np.ndarray, knee_pu: float = 1.5,
                        severity: float = 1.0) -> np.ndarray:
    """
    Simple CT saturation model: clip the secondary current beyond the
    knee point (knee_pu in pu). 'severity' (0..1) controls how harshly
    saturation distorts the waveform (1.0 = hard clipping).

    Real CT saturation also produces a phase-shifted, low-DC distortion;
    this clipping captures the dominant peak-truncation effect that
    creates apparent differential current.
    """
    knee = abs(knee_pu)
    if severity <= 0:
        return waveform.copy()

    # Soft clipping: tanh-style for smooth, hard-clip for severity=1
    if severity >= 1.0:
        return np.clip(waveform, -knee, knee)
    # Blend: severity ∈ (0,1) → blend between linear and clipped
    clipped = np.clip(waveform, -knee, knee)
    return (1.0 - severity) * waveform + severity * clipped


def add_noise(waveform: np.ndarray, noise_pct: float = 0.0) -> np.ndarray:
    """Add Gaussian noise (noise_pct = % of peak magnitude)."""
    if noise_pct <= 0:
        return waveform
    rng = np.random.default_rng(42)
    sigma = noise_pct / 100.0 * np.max(np.abs(waveform) + 1e-9)
    return waveform + rng.normal(0, sigma, size=waveform.shape)


def rms_per_cycle(waveform: np.ndarray, fs: float = 5000.0,
                  freq: float = 50.0) -> np.ndarray:
    """
    Sliding-window RMS over one fundamental cycle.
    Returns array same length as waveform (with leading edge held at first cycle's value).
    """
    N = max(int(fs / freq), 4)
    sq = waveform ** 2
    cumsum = np.concatenate(([0.0], np.cumsum(sq)))
    win_sum = cumsum[N:] - cumsum[:-N]
    rms = np.sqrt(win_sum / N)
    # Pad start with the first computed value
    pad = np.full(N - 1, rms[0] if len(rms) else 0.0)
    return np.concatenate([pad, rms])[:len(waveform)]


def fundamental_per_cycle(waveform: np.ndarray, fs: float = 5000.0,
                          freq: float = 50.0) -> np.ndarray:
    """
    Sliding DFT-style fundamental magnitude over one cycle.
    Returns peak magnitude of the 50/60 Hz component at each sample.
    """
    N = max(int(fs / freq), 4)
    n = np.arange(N)
    cos_kernel = np.cos(2 * np.pi * freq * n / fs)
    sin_kernel = np.sin(2 * np.pi * freq * n / fs)

    out = np.zeros_like(waveform)
    for i in range(N - 1, len(waveform)):
        seg = waveform[i - N + 1: i + 1]
        a = 2 / N * np.sum(seg * cos_kernel)
        b = 2 / N * np.sum(seg * sin_kernel)
        out[i] = np.sqrt(a * a + b * b)
    out[:N - 1] = out[N - 1] if len(out) > N else 0.0
    return out


def harmonic_per_cycle(waveform: np.ndarray, harmonic: int = 2,
                       fs: float = 5000.0,
                       fundamental_hz: float = 50.0) -> np.ndarray:
    """Sliding DFT magnitude of the n-th harmonic."""
    f_h = harmonic * fundamental_hz
    return fundamental_per_cycle(waveform, fs=fs, freq=f_h)
