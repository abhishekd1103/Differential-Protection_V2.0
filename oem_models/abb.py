"""
oem_models/abb.py
==================
ABB RET615 / RET670 transformer differential protection.

Source: Differential Protection Report § 4.1
- Idiff = |IW1_ref + IW2_ref|  (vector sum on HV reference base)
- Ibias = (|IW1_ref| + |IW2_ref|) / 2  (average magnitude)
- Three-section slope (RET670): IdMin → Slope2 → Slope3
- Breakpoints: EndSection1, EndSection2
- Harmonic restraint: 2nd + 5th + waveform blocking modes
"""

from core.differential_engine import BaseRelay
from core.slope_logic import triple_slope
from core.harmonic_restraint import block_decision


class ABBRelay(BaseRelay):
    name = "ABB RET615 / RET670"
    color = "#FF4444"
    oem_tag = "ABB"

    # Setting names exposed to UI (for dynamic parameter rendering)
    PARAM_SCHEMA = [
        ("IdMin",        "Low Operate Value (IdMin)",   "pu",   0.05, 0.60, 0.20, 0.01),
        ("Slope2",       "Slope Section 2",             "%",    10.0, 80.0, 30.0, 1.0),
        ("Slope3",       "Slope Section 3 (RET670)",    "%",    20.0, 100.0, 60.0, 1.0),
        ("EndSection1",  "End Section 1 (BP1)",         "pu",   0.50, 3.00, 1.25, 0.05),
        ("EndSection2",  "End Section 2 (BP2)",         "pu",   1.00, 6.00, 3.00, 0.10),
        ("HighSet",      "Instantaneous Stage",         "pu",   3.00, 30.0, 8.0, 0.5),
        ("H2_threshold", "2nd Harmonic Block Threshold","frac", 0.05, 0.40, 0.15, 0.01),
        ("H5_threshold", "5th Harmonic Block (OE)",     "frac", 0.10, 0.50, 0.30, 0.01),
    ]

    def calculate_idiff(self, I1, I2):
        # Vector sum on HV reference base (report § 4.1.3)
        return abs(I1 + I2)

    def calculate_ibias(self, I1, I2):
        # Average magnitude (report § 4.1.3)
        return (abs(I1) + abs(I2)) / 2.0

    def slope_characteristic(self, ibias):
        p = self.params
        return triple_slope(
            ibias,
            pickup=p["IdMin"],
            slope2=p["Slope2"] / 100.0,
            slope3=p["Slope3"] / 100.0,
            bp1=p["EndSection1"],
            bp2=p["EndSection2"],
        )

    def special_logic(self, idiff, i2nd=0.0, i5th=0.0):
        p = self.params
        # ABB supports 2nd + 5th + waveform blocking modes
        return block_decision(
            idiff, i2nd, i5th,
            h2_threshold=p.get("H2_threshold", 0.15),
            h5_threshold=p.get("H5_threshold", 0.30),
            enable_h2=p.get("enable_h2", True),
            enable_h5=p.get("enable_h5", False),
        )
