"""
oem_models/__init__.py
=======================
Registry of all OEM relay implementations.
"""

from oem_models.abb import ABBRelay
from oem_models.siemens import SiemensRelay
from oem_models.ge import GERelay
from oem_models.schneider import SchneiderRelay


OEM_REGISTRY = {
    "ABB":        ABBRelay,
    "Siemens":    SiemensRelay,
    "GE":         GERelay,
    "Schneider":  SchneiderRelay,
}


def get_relay(oem_key: str, params: dict):
    if oem_key not in OEM_REGISTRY:
        raise ValueError(f"Unknown OEM: {oem_key}")
    return OEM_REGISTRY[oem_key](params)


def default_params(oem_key: str) -> dict:
    cls = OEM_REGISTRY[oem_key]
    return {row[0]: row[5] for row in cls.PARAM_SCHEMA}
