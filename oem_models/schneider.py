"""
oem_models/schneider.py
========================
Schneider / Alstom MiCOM P63x (P632 / P643) transformer differential protection.

Source: Differential Protection Report § 4.4
- Idiff = |I1 - I2|  (after ratio + vector-group compensation)
- Ibias = (|I1| + |I2|) / 2  (average bias)
- K1 / K2 / IS1 / IS2 characteristic (P54x calculation sheet equations)
- Configurable zero-sequence filtering
"""

from core.differential_engine import BaseRelay
from core.slope_logic import micom_slope
from core.harmonic_restraint import block_decision


class SchneiderRelay(BaseRelay):
    name = "Schneider/Alstom MiCOM P63x"
    color = "#00DD77"
    oem_tag = "MiCOM"

    PARAM_SCHEMA = [
        ("K1",           "K1 — Slope 1",                "%",    10.0, 60.0, 30.0, 1.0),
        ("K2",           "K2 — Slope 2",                "%",    30.0, 100.0, 60.0, 1.0),
        ("IS1",          "IS1 — Initial Pickup",        "pu",   0.05, 0.50, 0.20, 0.01),
        ("IS2",          "IS2 — Breakpoint Bias",       "pu",   0.50, 5.00, 2.00, 0.05),
        ("HighSet",      "Highset Stage",               "pu",   3.00, 30.0, 7.0, 0.5),
        ("H2_threshold", "2nd Harmonic Threshold",      "frac", 0.05, 0.40, 0.15, 0.01),
        ("H5_threshold", "5th Harmonic (OE)",           "frac", 0.10, 0.50, 0.30, 0.01),
    ]

    def calculate_idiff(self, I1, I2):
        # Per report § 4.4.1: MiCOM uses Idiff = I1 - I2 with sign convention
        # opposite to "sum" but equivalent. With our zone-entry convention
        # (I2 negative when current exits), |I1 + I2| gives the same physical
        # magnitude as |I1 - I2_meas|.
        return abs(I1 + I2)

    def calculate_ibias(self, I1, I2):
        return (abs(I1) + abs(I2)) / 2.0

    def slope_characteristic(self, ibias):
        p = self.params
        return micom_slope(
            ibias,
            k1=p["K1"] / 100.0,
            k2=p["K2"] / 100.0,
            is1=p["IS1"],
            is2=p["IS2"],
        )

    def special_logic(self, idiff, i2nd=0.0, i5th=0.0):
        p = self.params
        return block_decision(
            idiff, i2nd, i5th,
            h2_threshold=p.get("H2_threshold", 0.15),
            h5_threshold=p.get("H5_threshold", 0.30),
            enable_h2=p.get("enable_h2", True),
            enable_h5=p.get("enable_h5", False),
        )
