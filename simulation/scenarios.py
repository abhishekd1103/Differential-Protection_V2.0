"""
simulation/scenarios.py
========================
RMS-level scenario builders. Returns (I1, I2, i2nd, i5th) in pu using
the "current entering protected zone" convention:
  • Positive I = current entering zone
  • Negative I = current exiting zone (through-fault)

Expected outcomes (with default OEM settings):
  Internal Fault   → TRIP
  External Fault   → RESTRAIN
  Inrush           → BLOCKED (harmonic restraint)
  CT Saturation    → RESTRAIN (high slope or max-of bias)
  Normal Load      → RESTRAIN
"""


def internal_fault(magnitude: float = 2.5, **_):
    """
    Internal fault: large net differential current.
    Both terminals see fault current flowing into the zone.
    """
    I1 = magnitude
    I2 = 0.05 * magnitude   # small back-feed (positive — into zone)
    return I1, I2, 0.02 * magnitude, 0.005 * magnitude


def external_fault(magnitude: float = 3.0, ct_error: float = 0.05, **_):
    """
    External (through) fault: high bias, small spill due to CT error.
    Current enters terminal 1 (+), exits terminal 2 (−).
    """
    I1 = magnitude
    I2 = -magnitude * (1.0 - ct_error)
    return I1, I2, 0.01 * magnitude, 0.003 * magnitude


def inrush(magnitude: float = 5.0, h2_ratio: float = 0.35, **_):
    """
    Transformer energization inrush: high differential + high 2nd harmonic.
    No secondary current during energization.
    """
    I1 = magnitude
    I2 = 0.0
    i2nd = h2_ratio * magnitude
    return I1, I2, i2nd, 0.05 * magnitude


def ct_saturation(magnitude: float = 4.0, sat_factor: float = 0.20, **_):
    """
    External fault with CT saturation: one CT under-reports during heavy
    through-fault, creating apparent differential (spill).

    Default sat_factor = 0.20 (20%) reflects properly-sized CTs operating
    near their knee. For severe saturation (>30%), engineers must tune
    slope and breakpoint settings — the scenario can be re-run with higher
    sat_factor from the UI to study slope-tuning needs.

    Real CT saturation produces some 2nd-harmonic, but slope security is
    the primary stability mechanism. Harmonic content here is kept ~7%
    so slope behavior is tested in isolation.
    """
    I1 = magnitude
    I2 = -magnitude * (1.0 - sat_factor)
    spill = sat_factor * magnitude
    i2nd = 0.07 * spill
    return I1, I2, i2nd, 0.03 * spill


def normal_load(magnitude: float = 1.0, **_):
    """Balanced load condition. Trivial mismatch only."""
    I1 = magnitude
    I2 = -magnitude * 0.99
    return I1, I2, 0.005 * magnitude, 0.002 * magnitude


SCENARIO_REGISTRY = {
    "Internal Fault":          internal_fault,
    "External Fault (Through)":external_fault,
    "Transformer Inrush":      inrush,
    "CT Saturation":           ct_saturation,
    "Normal Load":             normal_load,
}


SCENARIO_EMOJI = {
    "Internal Fault":          "🔴",
    "External Fault (Through)":"🟡",
    "Transformer Inrush":      "🟠",
    "CT Saturation":           "🔵",
    "Normal Load":             "🟢",
}


SCENARIO_EXPECTED = {
    "Internal Fault":          "TRIP",
    "External Fault (Through)":"RESTRAIN",
    "Transformer Inrush":      "BLOCKED",
    "CT Saturation":           "RESTRAIN",
    "Normal Load":             "RESTRAIN",
}
