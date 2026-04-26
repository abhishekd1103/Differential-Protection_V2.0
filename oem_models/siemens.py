"""
oem_models/siemens.py
======================
Siemens SIPROTEC 4 7UT6 transformer differential protection.

Source: Differential Protection Report § 4.2
- Idiff = |Σ Ik_comp|
- Irest ≈ Σ|Ik_comp| / 2 (stabilising current)
- Dual-slope characteristic + dynamic restraint via CT-saturation detector
- Harmonic restraint: 2nd inrush + 3rd/5th over-excitation
"""

from core.differential_engine import BaseRelay
from core.slope_logic import dual_slope
from core.harmonic_restraint import block_decision


class SiemensRelay(BaseRelay):
    name = "Siemens SIPROTEC 7UT6"
    color = "#00BBCC"
    oem_tag = "Siemens"

    PARAM_SCHEMA = [
        ("IS1",          "IDIFF> Pickup",               "pu",   0.05, 0.50, 0.20, 0.01),
        ("Slope1",       "Slope 1",                     "%",    10.0, 60.0, 25.0, 1.0),
        ("Slope2",       "Slope 2",                     "%",    30.0, 100.0, 60.0, 1.0),
        ("Breakpoint",   "Breakpoint",                  "pu",   0.50, 4.00, 1.50, 0.05),
        ("HighSet",      "IDIFF>> Instantaneous",       "pu",   3.00, 30.0, 7.5, 0.5),
        ("H2_threshold", "2nd Harmonic Threshold",      "frac", 0.05, 0.40, 0.15, 0.01),
        ("H5_threshold", "5th Harmonic (OE)",           "frac", 0.10, 0.50, 0.30, 0.01),
        ("CT_sat_factor","CT Saturation Slope Multiplier", "x", 1.0,  2.5, 1.0, 0.05),
    ]

    def calculate_idiff(self, I1, I2):
        return abs(I1 + I2)

    def calculate_ibias(self, I1, I2):
        # Stabilising current — average magnitude (report § 4.2.2)
        return (abs(I1) + abs(I2)) / 2.0

    def slope_characteristic(self, ibias):
        p = self.params
        base = dual_slope(
            ibias,
            pickup=p["IS1"],
            slope1=p["Slope1"] / 100.0,
            slope2=p["Slope2"] / 100.0,
            breakpoint=p["Breakpoint"],
        )
        # CT saturation detector adds dynamic restraint (report § 4.2.3)
        return base * p.get("CT_sat_factor", 1.0)

    def special_logic(self, idiff, i2nd=0.0, i5th=0.0):
        p = self.params
        return block_decision(
            idiff, i2nd, i5th,
            h2_threshold=p.get("H2_threshold", 0.15),
            h5_threshold=p.get("H5_threshold", 0.30),
            enable_h2=p.get("enable_h2", True),
            enable_h5=p.get("enable_h5", False),
        )
