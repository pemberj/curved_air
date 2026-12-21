"""
Unit helpers built on AstroPy.units

Datasheets often mix SI and US customary units, so a few non-default units are needed.
They are *not* enabled globally; the `parse_unit` function enables them only while
parsing, so importing this package does not change astropy's behaviour.

>>> from optical_adhesives.units import u, psi, month
>>> (3000 * psi).to(u.MPa)
>>> 8 * month
"""

from __future__ import annotations

from typing import Any

import astropy.units as u
from astropy.units import Unit, imperial

psi: Unit = imperial.psi
mil: Unit = imperial.mil
month: Unit = u.def_unit(
    "month",
    u.year / 12,
    doc="1/12 of a Julian year (30.44 d)",
)


def parse_unit(text: str) -> u.UnitBase:
    """Parse a unit string, also accepting imperial units and ``month``."""
    with imperial.enable(), u.add_enabled_units([month]):
        return u.Unit(text)


def check_quantity(value: Any, unit: u.UnitBase, name: str) -> u.Quantity:  # noqa: ANN401
    """
    This function is a helper for validating that a value is a Quantity of the expected
    physical type, or ome compatible with it.

    A bare number raises `TypeError`
    A quantity of the wrong physical type raises `astropy.units.UnitTypeError`.

    deg_C <-> K counts as convertible.
    """

    if not isinstance(value, u.Quantity):
        raise TypeError(
            f"{name}: expected a Quantity convertible to {unit}, got {value!r}"
        )
    if not value.unit.is_equivalent(unit, equivalencies=u.temperature()):
        raise u.UnitTypeError(f"{name}: {value.unit} is not convertible to {unit}")
    return value


def check_units(obj: Any, units: dict[str, u.UnitBase]) -> None:  # noqa: ANN401
    """
    This function is used to check ALL fields of a dataclass that are expected to be
    Quantities with specific units.

    It applies the `check_quantity` function to each field, raising an exception if any
    field is not a Quantity or not convertible to the expected unit.
    """

    for name, unit in units.items():
        value = getattr(obj, name)
        if value is not None:
            check_quantity(value, unit, f"{type(obj).__name__}.{name}")
