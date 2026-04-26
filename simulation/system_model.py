"""
simulation/system_model.py
===========================
Power system component models:
  - Transformer rated current calculation (from MVA, kV)
  - CT secondary current and matching factor
  - Per-unit conversion utilities
  - CT class behavior (5P20, PX) — knee point estimate
"""

import numpy as np


def transformer_rated_current(mva: float, kv: float, three_phase: bool = True) -> float:
    """
    Rated line current of a transformer winding.

    I_rated = MVA × 1000 / (√3 × kV)   for 3-phase
    I_rated = MVA × 1000 / kV          for single-phase
    """
    if kv <= 0:
        return 0.0
    if three_phase:
        return mva * 1000.0 / (np.sqrt(3.0) * kv)
    return mva * 1000.0 / kv


def ct_secondary_current(primary_a: float, ct_ratio: str) -> float:
    """
    CT secondary current from primary current and CT ratio string like '1000/1' or '600/5'.
    """
    try:
        p, s = ct_ratio.split("/")
        ratio = float(p) / float(s)
        return primary_a / ratio if ratio > 0 else 0.0
    except Exception:
        return 0.0


def parse_ct_ratio(ct_ratio: str) -> tuple:
    """Return (primary, secondary) numeric values from a CT-ratio string."""
    try:
        p, s = ct_ratio.split("/")
        return float(p), float(s)
    except Exception:
        return 1.0, 1.0


def matching_factor(ct_primary_w1: float, ct_primary_w2: float,
                    v_w1_kv: float, v_w2_kv: float) -> dict:
    """
    Compute amplitude (matching) factor between two windings, GE T60 style:
        M(w) = CT_prim(w) × V_nom(w) / [CT_prim(w_ref) × V_nom(w_ref)]
    Reference winding = winding 1 (HV by convention).
    """
    if ct_primary_w1 <= 0 or v_w1_kv <= 0:
        return {"M_w1": 1.0, "M_w2": 1.0}
    M_w1 = 1.0
    M_w2 = (ct_primary_w2 * v_w2_kv) / (ct_primary_w1 * v_w1_kv)
    return {"M_w1": M_w1, "M_w2": M_w2}


def ct_class_knee_estimate(ct_class: str, secondary_rating: float = 1.0,
                           burden_va: float = 5.0,
                           knee_provided: float = None) -> float:
    """
    Estimate knee-point voltage from CT class designation.

    Common classes:
        5P20  → 5% accuracy at 20× rated current (protection)
        10P20 → 10% accuracy at 20× rated current
        PX    → low-leakage class — knee specified directly
        PR    → remanence-controlled class

    If knee_provided is given, return that value. Otherwise estimate
    by Vk ≈ ALF × (I_sec × R_burden + I_sec² × R_winding/I_sec). Simplified:
        Vk ≈ ALF × I_sec × R_total
    where R_total ≈ burden_VA / I_sec² + winding resistance (~0.5 Ω typical).
    """
    if knee_provided is not None and knee_provided > 0:
        return knee_provided

    # Parse ALF from the class code (the number after P)
    alf = 20  # default
    cls = ct_class.upper().strip()
    if "P" in cls and cls != "PX":
        try:
            parts = cls.split("P")
            if len(parts) > 1 and parts[1].isdigit():
                alf = int(parts[1])
        except Exception:
            alf = 20
    elif cls == "PX":
        return 200.0  # PX class — typically high knee, requires actual test data

    if secondary_rating <= 0:
        secondary_rating = 1.0
    r_burden = burden_va / (secondary_rating ** 2)
    r_winding = 0.5
    return alf * secondary_rating * (r_burden + r_winding)


def per_unit_conversion(current_amps: float, base_amps: float) -> float:
    """Convert primary amps to per-unit on a chosen base."""
    if base_amps <= 0:
        return 0.0
    return current_amps / base_amps
