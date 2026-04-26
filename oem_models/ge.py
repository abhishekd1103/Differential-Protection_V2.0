"""
oem_models/ge.py
=================
GE Multilin T60 transformer differential protection.

Source: Differential Protection Report § 4.3
- Idiff = |I1_COMP + I2_COMP|
- Irest = max(|I1_COMP|, |I2_COMP|)  ← MAX-OF principle (high stability)
- Slope = Idiff / Irest × 100% (GE-specific definition)
- Two slopes with blended transition between B1 and B2
- Adaptive 2nd-harmonic restraint (magnitude + phase)
"""

from core.differential_engine import BaseRelay
from core.slope_logic import ge_blended_slope
from core.harmonic_restraint import block_decision


class GERelay(BaseRelay):
    name = "GE Multilin T60"
    color = "#4499FF"
    oem_tag = "GE"

    PARAM_SCHEMA = [
        ("PKP",          "Minimum Pickup (Min PKP)",    "pu",   0.05, 0.50, 0.20, 0.01),
        ("Slope1",       "Slope 1",                     "%",    10.0, 60.0, 25.0, 1.0),
        ("Slope2",       "Slope 2 (T60: up to 98%)",    "%",    50.0, 100.0, 90.0, 1.0),
        ("Break1",       "Break 1 (B1)",                "pu",   0.30, 3.00, 1.00, 0.05),
        ("Break2",       "Break 2 (B2)",                "pu",   1.00, 6.00, 3.00, 0.10),
        ("HighSet",      "Unrestrained 87/50 Highset",  "pu",   3.00, 30.0, 8.0, 0.5),
        ("H2_threshold", "2nd Harmonic Threshold",      "frac", 0.05, 0.40, 0.15, 0.01),
        ("H5_threshold", "5th Harmonic (OE)",           "frac", 0.10, 0.50, 0.30, 0.01),
    ]

    def calculate_idiff(self, I1, I2):
        return abs(I1 + I2)

    def calculate_ibias(self, I1, I2):
        # MAX-OF principle (report § 4.3.2) — provides high stability
        # under severe CT saturation since at least one terminal stays large
        return max(abs(I1), abs(I2))

    def slope_characteristic(self, ibias):
        p = self.params
        return ge_blended_slope(
            ibias,
            pkp=p["PKP"],
            s1=p["Slope1"] / 100.0,
            s2=p["Slope2"] / 100.0,
            b1=p["Break1"],
            b2=p["Break2"],
        )

    def special_logic(self, idiff, i2nd=0.0, i5th=0.0):
        p = self.params
        # GE T60 adaptive 2nd-harmonic logic (magnitude check shown here;
        # full adaptive uses phase angle between H1 and H2 in firmware)
        return block_decision(
            idiff, i2nd, i5th,
            h2_threshold=p.get("H2_threshold", 0.15),
            h5_threshold=p.get("H5_threshold", 0.30),
            enable_h2=p.get("enable_h2", True),
            enable_h5=p.get("enable_h5", False),
        )
