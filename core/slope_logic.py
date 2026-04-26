"""
core/slope_logic.py
====================
Reusable piecewise-linear slope characteristic helpers.
"""

import numpy as np


def piecewise_slope(ibias: float, breakpoints: list, slopes: list,
                    pickup: float) -> float:
    """
    Generic N-segment piecewise slope characteristic.

    Args:
        ibias: bias current (pu)
        breakpoints: ascending list of breakpoint Ibias values [bp1, bp2, ...]
        slopes: list of slopes per segment (fractional, e.g., 0.30 for 30%)
                Length must be len(breakpoints)+1.
        pickup: minimum operate threshold at zero bias (pu)

    Returns:
        Threshold Idiff at this Ibias.
    """
    if len(slopes) != len(breakpoints) + 1:
        raise ValueError("slopes must have len(breakpoints)+1 elements")

    threshold = pickup
    prev_bp = 0.0
    for i, bp in enumerate(breakpoints):
        if ibias <= bp:
            return threshold + slopes[i] * (ibias - prev_bp)
        threshold += slopes[i] * (bp - prev_bp)
        prev_bp = bp
    # Beyond last breakpoint — last segment
    return threshold + slopes[-1] * (ibias - prev_bp)


def dual_slope(ibias: float, pickup: float, slope1: float,
               slope2: float, breakpoint: float) -> float:
    """
    Classic dual-slope percentage-differential characteristic.

    Region 1 (Ibias ≤ BP):   Idiff > pickup + S1·Ibias
    Region 2 (Ibias > BP):   Idiff > pickup + S1·BP + S2·(Ibias − BP)
    """
    if ibias <= breakpoint:
        return pickup + slope1 * ibias
    return pickup + slope1 * breakpoint + slope2 * (ibias - breakpoint)


def triple_slope(ibias: float, pickup: float, slope2: float, slope3: float,
                 bp1: float, bp2: float) -> float:
    """
    ABB RET670-style three-section characteristic.

    Section 1 (0 ≤ Ibias ≤ BP1):    Idiff > IdMin (flat)
    Section 2 (BP1 < Ibias ≤ BP2):  Idiff > IdMin + S2·(Ibias − BP1)
    Section 3 (Ibias > BP2):        Idiff > T(BP2) + S3·(Ibias − BP2)
    """
    if ibias <= bp1:
        return pickup
    if ibias <= bp2:
        return pickup + slope2 * (ibias - bp1)
    t_bp2 = pickup + slope2 * (bp2 - bp1)
    return t_bp2 + slope3 * (ibias - bp2)


def ge_blended_slope(irest: float, pkp: float, s1: float, s2: float,
                     b1: float, b2: float) -> float:
    """
    GE T60 percent-differential characteristic with blended transition.

    Slope = Idiff / Irest × 100% (GE-specific definition).

    Irest < B1:        threshold = max(PKP, S1·Irest)
    B1 ≤ Irest ≤ B2:   blended (linear interpolation between S1 and S2)
    Irest > B2:        threshold = max(PKP, S2·Irest)
    """
    if irest < b1:
        return max(pkp, s1 * irest)
    if irest <= b2:
        blend = (irest - b1) / max(b2 - b1, 1e-9)
        slope_eff = s1 + blend * (s2 - s1)
        return max(pkp, slope_eff * irest)
    return max(pkp, s2 * irest)


def micom_slope(ibias: float, k1: float, k2: float,
                is1: float, is2: float) -> float:
    """
    Schneider/Alstom MiCOM P63x characteristic (P54x calculation sheet).

    Slope 1 region (Ibias ≤ IS2):  Idiff > k1·Ibias + IS1
    Slope 2 region (Ibias > IS2):  Idiff > k2·Ibias − (k2 − k1)·IS2 + IS1
    """
    if ibias <= is2:
        return k1 * ibias + is1
    return k2 * ibias - (k2 - k1) * is2 + is1
