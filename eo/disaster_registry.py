"""IEOS disaster registry.

Only enabled disasters can generate or transmit emergency alerts.
Future disaster modules can be registered without changing the
common communication and dashboard infrastructure.
"""

from dataclasses import dataclass
from typing import Callable, Optional
import re


@dataclass(frozen=True)
class DisasterModule:
    code: str
    display_name: str
    enabled: bool
    description: str
    detector: Optional[Callable] = None


_MODULES = {
    "FIRE": DisasterModule(
        code="FIRE",
        display_name="Fire",
        enabled=True,
        description="Active fire detection module."
    ),
    "FLOOD": DisasterModule(
        code="FLOOD",
        display_name="Flood",
        enabled=True,
        description="Active flood detection and segmentation module."
    ),
    "LANDSLIDE": DisasterModule(
        code="LANDSLIDE",
        display_name="Landslide",
        enabled=False,
        description="Reserved for future landslide detection."
    ),
    "CYCLONE": DisasterModule(
        code="CYCLONE",
        display_name="Cyclone",
        enabled=False,
        description="Reserved for future multi-temporal cyclone analysis."
    ),
    "OTHER": DisasterModule(
        code="OTHER",
        display_name="Other",
        enabled=False,
        description="Reserved for a future disaster detection module."
    ),
}


def get_module(code: str) -> Optional[DisasterModule]:
    return _MODULES.get(str(code).upper())


def is_enabled_disaster(code: str) -> bool:
    module = get_module(code)
    return module is not None and module.enabled


def enabled_disaster_codes() -> tuple[str, ...]:
    return tuple(
        code for code, module in _MODULES.items()
        if module.enabled
    )


def planned_disaster_modules() -> tuple[DisasterModule, ...]:
    return tuple(
        module for module in _MODULES.values()
        if not module.enabled
    )


def all_disaster_modules() -> tuple[DisasterModule, ...]:
    return tuple(_MODULES.values())


def register_disaster_module(module: DisasterModule) -> None:
    """Register a future detector without changing common system modules."""
    code = str(module.code).upper()

    if not re.fullmatch(r"[A-Z][A-Z0-9_]{1,31}", code):
        raise ValueError("Invalid disaster module code")

    if code in _MODULES:
        raise ValueError(f"Disaster module already exists: {code}")

    if not module.enabled:
        raise ValueError("A registered detector must be enabled")

    if module.detector is None or not callable(module.detector):
        raise ValueError("An enabled future module requires a detector callable")

    _MODULES[code] = DisasterModule(
        code=code,
        display_name=module.display_name,
        enabled=True,
        description=module.description,
        detector=module.detector,
    )
