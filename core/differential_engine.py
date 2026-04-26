"""
core/differential_engine.py
============================
Base differential relay class and evaluation logic.
All OEM-specific relays inherit from BaseRelay.
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseRelay(ABC):
    """
    Abstract base class for all OEM relay implementations.

    Convention: I1, I2 are *compensated* per-unit currents flowing INTO the
    protected zone. Sign of I2 reflects polarity (negative when current
    exits zone via terminal 2 — through-fault condition).
    """

    name = "Generic"
    color = "#888888"
    oem_tag = "Generic"

    def __init__(self, params: dict):
        self.params = dict(params)  # shallow copy

    # ---------- abstract methods (each OEM must implement) ----------
    @abstractmethod
    def calculate_idiff(self, I1: float, I2: float) -> float:
        """Differential (operate) current on the configured base."""

    @abstractmethod
    def calculate_ibias(self, I1: float, I2: float) -> float:
        """Bias / restraint current — OEM-specific (avg, max, or sum)."""

    @abstractmethod
    def slope_characteristic(self, ibias: float) -> float:
        """Trip threshold (Idiff) at a given Ibias on the slope curve."""

    def special_logic(self, idiff: float, i2nd: float = 0.0,
                      i5th: float = 0.0) -> tuple:
        """
        OEM-specific blocking / restraint flags.
        Returns: (block_flag: bool, reason: str)
        Default = harmonic restraint based on H2/H1 ratio.
        """
        h2_thr = self.params.get("H2_threshold", 0.15)
        if idiff > 1e-6:
            ratio = i2nd / idiff
            if ratio >= h2_thr:
                return True, f"2nd-harmonic ratio {ratio*100:.1f}% ≥ block threshold {h2_thr*100:.0f}% (inrush)"
        return False, ""

    # ---------- universal evaluator ----------
    def evaluate(self, I1: float, I2: float,
                 i2nd: float = 0.0, i5th: float = 0.0) -> dict:
        """
        Full trip decision pipeline:
          1) compute Idiff, Ibias
          2) compute slope-curve threshold at this Ibias
          3) apply harmonic / saturation blocks (only if Idiff would otherwise trip)
          4) return decision + diagnostic dict

        Note on harmonic block: only meaningful when Idiff > threshold AND above
        a minimum operate level. Below that, the relay isn't considering trip
        anyway — flagging "blocked" would be misleading.
        """
        idiff = self.calculate_idiff(I1, I2)
        ibias = self.calculate_ibias(I1, I2)
        threshold = self.slope_characteristic(ibias)

        # Highset (instantaneous) override — trips even if blocked
        highset = self.params.get("HighSet", float("inf"))
        highset_trip = idiff >= highset

        # Would the operating point trip if there were no harmonic block?
        would_operate = idiff > threshold

        # Only evaluate harmonic block when relay is genuinely trying to operate.
        # Real relays gate harmonic restraint on Idiff exceeding a minimum operate level.
        if would_operate or highset_trip:
            blocked, block_reason = self.special_logic(idiff, i2nd, i5th)
        else:
            blocked, block_reason = False, ""

        # Final decision
        if highset_trip:
            tripped, reason = True, f"HIGHSET trip — Idiff {idiff:.3f} ≥ {highset:.2f} pu (instantaneous)"
        elif blocked:
            tripped, reason = False, f"BLOCKED — {block_reason}"
        elif would_operate:
            margin = idiff - threshold
            reason = f"Operating point above slope by {margin:.3f} pu — internal fault confirmed"
            tripped = True
        else:
            margin = threshold - idiff
            reason = f"Operating point {margin:.3f} pu below threshold — restrained (stable)"
            tripped = False

        return {
            "idiff": idiff,
            "ibias": ibias,
            "threshold": threshold,
            "harmonic_blocked": blocked,
            "highset_trip": highset_trip,
            "tripped": tripped,
            "margin": idiff - threshold,
            "reason": reason,
        }

    def characteristic_curve(self, ibias_range: np.ndarray) -> np.ndarray:
        """Vectorized threshold computation over an Ibias array."""
        return np.array([self.slope_characteristic(ib) for ib in ibias_range])
