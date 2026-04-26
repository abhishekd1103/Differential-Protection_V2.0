"""
core/harmonic_restraint.py
===========================
Harmonic detection (2nd, 5th) and blocking logic.
Used by all OEMs but with different thresholds and modes.
"""

import numpy as np


def harmonic_ratio(idiff: float, ih: float) -> float:
    """Harmonic content ratio H_n / H_1."""
    return ih / idiff if idiff > 1e-9 else 0.0


def block_decision(idiff: float, i2nd: float, i5th: float,
                   h2_threshold: float = 0.15,
                   h5_threshold: float = 0.30,
                   enable_h2: bool = True,
                   enable_h5: bool = False) -> tuple:
    """
    Apply harmonic blocking.

    Returns:
        (blocked: bool, reason: str)
    """
    if enable_h2:
        r2 = harmonic_ratio(idiff, i2nd)
        if r2 >= h2_threshold:
            return True, f"2nd-harmonic restraint: H2/H1 = {r2*100:.1f}% ≥ {h2_threshold*100:.0f}%"

    if enable_h5:
        r5 = harmonic_ratio(idiff, i5th)
        if r5 >= h5_threshold:
            return True, f"5th-harmonic restraint (over-excitation): H5/H1 = {r5*100:.1f}% ≥ {h5_threshold*100:.0f}%"

    return False, ""


def extract_harmonics_dft(waveform: np.ndarray, fs: float,
                          fundamental_hz: float = 50.0) -> dict:
    """
    Compute fundamental and 2nd, 3rd, 5th harmonic magnitudes
    from a time-domain waveform using a DFT over one fundamental cycle.

    Args:
        waveform: time-domain samples (most recent cycle)
        fs: sampling frequency (Hz)
        fundamental_hz: system frequency (50 or 60 Hz)

    Returns:
        dict {h1, h2, h3, h5} of RMS magnitudes (pu).
    """
    n = len(waveform)
    if n < 4:
        return {"h1": 0.0, "h2": 0.0, "h3": 0.0, "h5": 0.0}

    # FFT of last full cycle
    cycle_samples = int(fs / fundamental_hz)
    if cycle_samples < 4:
        cycle_samples = n
    cycle_samples = min(cycle_samples, n)

    seg = waveform[-cycle_samples:]
    spectrum = np.fft.rfft(seg) / (cycle_samples / 2.0)
    # bin index = harmonic number (h1 → bin 1, h2 → bin 2, ...)

    def mag(bin_idx):
        if bin_idx >= len(spectrum):
            return 0.0
        return abs(spectrum[bin_idx]) / np.sqrt(2)  # peak → RMS

    return {
        "h1": mag(1),
        "h2": mag(2),
        "h3": mag(3),
        "h5": mag(5),
    }
