"""
A data structure describing optical adhesives

A sinlge adhesive type is represented by 'Adhesive'

Each 'Adhesive' contains information about its cure process (type, temperature, time,
etc.), optical properties (refractive index, transmission spectrum), mechanical
properties (tensile strength, modulus, elongation, hardness), quality of its adhesion to
various substrates, and logistics (shelf life, prices).

Every dimensional value is an AstroPy Quantity, which captures the value as well as the
unit, eg. viscosity=300 * u.cP or wavelength=[350, 400] * u.nm.

Units are checked on construction of various classes

Anything a datasheet does not state is None rather than any guess
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

import astropy.units as u
import numpy as np
from astropy.units import Quantity
from numpy.typing import NDArray  # noqa: TC002

from curved_air.adhesives.units import check_units, month

if TYPE_CHECKING:
    from collections.abc import Iterator


type ArrayQuantity = Quantity
type ScalarQuantity = Quantity

CureMechanism = Literal[
    "uv",
    "visible",
    "heat",
    "moisture",
    "two_part",
    "room_temperature",
]

Substrate = Literal[
    "glass",
    "metal",
    "plastic",
    "ceramic",
    "optical_fiber",
    "silicon",
    "pcb",
    "other",
]


@dataclass
class HeatCureSchedule:
    temperature: ScalarQuantity
    time: ScalarQuantity
    note: str | None = None

    UNITS: ClassVar[dict[str, u.UnitBase]] = {"temperature": u.deg_C, "time": u.s}

    def __post_init__(self) -> None:
        check_units(self, self.UNITS)


@dataclass
class Cure:
    """How the adhesive is cured"""

    mechanisms: CureMechanism | list[CureMechanism] = field(default_factory=list)
    uv_range: ArrayQuantity | None = None  # [lo, hi]
    visible_range: ArrayQuantity | None = None  # [lo, hi]
    peak_sensitivity: ScalarQuantity | None = None
    energy_full_cure: ScalarQuantity | None = (
        None  # radiant exposure in Joules per square centimeter or equivalent
    )
    heat_schedules: tuple[HeatCureSchedule, ...] = field(default_factory=tuple)
    oxygen_inhibited: bool | None = None  # True -> surface stays tacky in air
    secondary_heat_cure_required: bool | None = None
    notes: str | None = None

    UNITS: ClassVar[dict[str, u.UnitBase]] = {
        "uv_range": u.nm,
        "visible_range": u.nm,
        "peak_sensitivity": u.nm,
        "energy_full_cure": u.J / u.cm**2,
    }

    def __post_init__(self) -> None:
        if isinstance(self.mechanisms, str):
            self.mechanisms: list[CureMechanism] = [self.mechanisms]
        check_units(self, self.UNITS)
        for name in ("uv_range", "visible_range"):
            r = getattr(self, name)
            if r is not None and r.shape != (2,):
                raise ValueError(f"Cure.{name}: expected [lo, hi], got {r}")

    @property
    def is_dual_cure(self) -> bool:
        return len(self.mechanisms) > 1

    def cures_with(self, *mechanisms: CureMechanism | str) -> bool:
        return all(m in self.mechanisms for m in mechanisms)


@dataclass
class Adhesion:
    """Adhesion of the cured adhesive to one substrate"""

    substrate: Substrate
    rating: Literal["excellent", "good", "fair", "poor", "unknown"] = "unknown"
    material: str | None = None  # e.g. "polycarbonate", "aluminum"
    strength: ScalarQuantity | None = (
        None  # quantitative bond strength (pressure) in megapascals or equivalent
    )
    test: str | None = None  # e.g. "lap shear", "tensile"
    note: str | None = None

    UNITS: ClassVar[dict[str, u.UnitBase]] = {"strength": u.MPa}

    def __post_init__(self) -> None:
        check_units(self, self.UNITS)


@dataclass
class Mechanical:
    """Bulk mechanical properties of the cured adhesive"""

    tensile_strength: ScalarQuantity | None = None  # megapascals
    modulus: ScalarQuantity | None = None  # megapascals
    fractional_elongation_at_failure: float | None = None
    hardness_shore_d: float | None = None  # Shore scales are dimensionless
    hardness_shore_a: float | None = None

    UNITS: ClassVar[dict[str, u.UnitBase]] = {
        "tensile_strength": u.MPa,
        "modulus": u.MPa,
    }

    def __post_init__(self) -> None:
        check_units(self, self.UNITS)


@dataclass
class Dispersion:
    """Refractive index tabulated against wavelength"""

    wavelength: ArrayQuantity
    index: tuple[float, ...]

    UNITS: ClassVar[dict[str, u.UnitBase]] = {"wavelength": u.nm}

    def __post_init__(self) -> None:
        check_units(self, self.UNITS)

        if len(self.wavelength) != len(self.index):
            raise ValueError("wavelength and index arrays differ in length")

    @overload
    def at(self, wl: ScalarQuantity) -> float | None: ...

    @overload
    def at(self, wl: ArrayQuantity) -> NDArray[np.floating]: ...

    def at(
        self,
        wl: ScalarQuantity | ArrayQuantity,
    ) -> NDArray[np.floating] | float | None:
        """
        Linearly interpolated index, or None outside the tabulated range
        """

        assert isinstance(wl, Quantity)
        assert wl.unit.is_equivalent(u.nm)

        if not wl.isscalar:
            return np.array([self.at(w) for w in wl])

        x: float = wl.to(u.nm).value
        nm = self.wavelength.to(u.nm).value
        order: NDArray[np.int_] = np.argsort(nm)
        grid, n = nm[order], np.asarray(self.index)[order]
        if not grid[0] <= x <= grid[-1]:
            return None
        return float(np.interp(x, grid, n))


@dataclass
class TransmissionSpectrum:
    """Optical transmission of a cured film as a function of wavelength

    Transmission is reported in fractional (dimensionless) units (0-1)

    Quantities such as 90 * u.percent are converted to fractions on construction
    """

    wavelength: ArrayQuantity
    transmission: NDArray[np.floating]
    source: Literal["tabulated", "digitized", "measured"]
    thickness: ScalarQuantity | None = None
    note: str | None = None

    UNITS: ClassVar[dict[str, u.UnitBase]] = {"wavelength": u.nm, "thickness": u.um}

    def __post_init__(self) -> None:
        check_units(self, self.UNITS)

        t = self.transmission

        if isinstance(t, Quantity):
            t = t.to(u.dimensionless_unscaled).value

        t: NDArray = np.array(t, dtype=float)

        wl = Quantity(self.wavelength, copy=True)

        if wl.shape != t.shape:
            raise ValueError("wavelength and transmission arrays differ in length")

        if np.any(np.diff(wl.to(u.nm).value) < 0):
            raise ValueError("wavelengths must be ascending")

        if np.any((t < 0) | (t > 1)):
            raise ValueError("transmission must be a fraction between 0 and 1")

        t.setflags(write=False)
        wl.setflags(write=False)

        self.transmission: NDArray = t
        self.wavelength: ArrayQuantity = wl

    # internal: plain array in nm
    def _nm(self) -> np.ndarray:
        return self.wavelength.to(u.nm).value

    @property
    def range(self) -> Quantity:
        return self.wavelength[[0, -1]]

    @overload
    def at(self, wl: ScalarQuantity) -> float | None: ...

    @overload
    def at(self, wl: ArrayQuantity) -> NDArray[np.floating] | None: ...

    def at(
        self, wl: ScalarQuantity | ArrayQuantity
    ) -> float | NDArray[np.floating] | None:
        """
        Linearly interpolated transmission (fraction), or None outside the data
        """

        assert isinstance(wl, Quantity)
        assert wl.unit.is_equivalent(u.nm)

        if not wl.isscalar:
            return np.array([self.at(w) for w in wl])

        x: float = wl.to(u.nm).value
        grid = self._nm()
        if not grid[0] <= x <= grid[-1]:
            return None
        return float(np.interp(x, grid, self.transmission))

    def mean(
        self, lo: Quantity, hi: Quantity, step: Quantity = 1 * u.nm
    ) -> float | None:
        """Mean transmission over [lo, hi]; None if the band is not fully covered."""

        assert isinstance(lo, Quantity)
        assert isinstance(hi, Quantity)
        assert isinstance(step, Quantity)

        assert lo.unit.is_equivalent(u.nm)
        assert hi.unit.is_equivalent(u.nm)
        assert step.unit.is_equivalent(u.nm)

        lo_nm: float = lo.to(u.nm).value
        hi_nm: float = hi.to(u.nm).value
        step_nm: float = step.to(u.nm).value

        grid: NDArray = self._nm()

        if lo_nm < grid[0] or hi_nm > grid[-1]:
            return None

        n: int = max(int((hi_nm - lo_nm) / step_nm), 1)
        x: NDArray = np.linspace(lo_nm, hi_nm, n + 1)

        return float(np.interp(x, grid, self.transmission).mean())

    def within(self, lo: Quantity, hi: Quantity) -> NDArray[np.floating] | None:
        """
        Transmission at every data point inside [lo, hi], plus both end points
        (interpolated); None if the data does not cover the whole band
        """

        lo_nm: float = lo.to(u.nm).value
        hi_nm: float = hi.to(u.nm).value
        grid: NDArray = self._nm()

        if lo_nm < grid[0] or hi_nm > grid[-1]:
            return None

        inside: NDArray[np.bool_] = (grid > lo_nm) & (grid < hi_nm)
        x: NDArray = np.concatenate([[lo_nm], grid[inside], [hi_nm]])
        return np.interp(x, grid, self.transmission)

    def cut_on(self, threshold: float = 0.5) -> Quantity | None:
        """First wavelength (from the blue end) where transmission rises above threshold."""
        wl, t = self._nm(), self.transmission

        if t[0] >= threshold:
            return None  # already above threshold at the start of the data

        for i in range(1, len(wl)):
            if t[i] >= threshold:
                f = (threshold - t[i - 1]) / (t[i] - t[i - 1])
                return float(wl[i - 1] + f * (wl[i] - wl[i - 1])) * u.nm

        return None


@dataclass
class Price:
    """
    A price point (list price from a vendor) or a relative tier.

    Currency is not a physical unit, so `amount` is a plain number with a separate
    `currency` code.
    """

    tier: Literal["low", "medium", "high", "very_high"] | None = None
    amount: float | None = None
    currency: str | None = None  # ISO code, e.g. "USD", "EUR"
    package: str | None = None  # e.g. "1 oz bottle"
    package_volume: ScalarQuantity | None = None
    package_mass: ScalarQuantity | None = None
    vendor: str | None = None
    url: str | None = None
    date: str | None = None  # ISO date the price was observed

    UNITS: ClassVar[dict[str, u.UnitBase]] = {
        "package_volume": u.ml,
        "package_mass": u.g,
    }

    def __post_init__(self) -> None:
        check_units(self, self.UNITS)

    @property
    def per_volume(self) -> Quantity | None:
        """
        Price per mL (in `currency`), e.g. `2.3 / mL`
        """

        if self.amount is None or self.package_volume is None:
            return None
        return (self.amount / self.package_volume).to(1 / u.ml)


@dataclass
class Adhesive:
    manufacturer: str
    name: str  # e.g. "NOA 61"
    category: Literal["optical", "electronic", "blocking", "coating", "other"]
    description: str
    cure: Cure

    # Optical
    refractive_index_liquid: float | None = None
    refractive_index_cured: float | None = None
    dispersion: Dispersion | None = None  # cured index vs wavelength
    transmission: TransmissionSpectrum | None = None
    color: str | None = None

    # Physical / mechanical
    viscosity: ScalarQuantity | None = None
    viscosity_max: ScalarQuantity | None = None  # when the datasheet gives a range
    mechanical: Mechanical = field(default_factory=Mechanical)
    adhesion: tuple[Adhesion, ...] = field(default_factory=tuple)
    service_temp_min: ScalarQuantity | None = None
    service_temp_max: ScalarQuantity | None = None
    fractional_linear_shrinkage: float | None = None
    fractional_volumetric_shrinkage: float | None = None

    # Logistics
    shelf_life: ScalarQuantity | None = None
    prices: tuple[Price, ...] = field(default_factory=tuple)

    # Provenance / everything else
    applications: tuple[str, ...] = field(default_factory=tuple)
    certifications: tuple[str, ...] = field(
        default_factory=tuple
    )  # e.g. "MIL-A-3920", "USP Class VI"
    datasheet_url: str | None = None
    # Quantities where a unit applies, floats for dimensionless numbers,
    # strings for qualitative information.
    other_properties: dict[str, Quantity | float | str] = field(default_factory=dict)
    notes: tuple[str, ...] = field(default_factory=tuple)

    UNITS: ClassVar[dict[str, u.UnitBase]] = {
        "viscosity": u.cP,
        "viscosity_max": u.cP,
        "service_temp_min": u.deg_C,
        "service_temp_max": u.deg_C,
        "shelf_life": month,
    }

    def __post_init__(self) -> None:
        check_units(self, self.UNITS)

    @property
    def id(self) -> str:
        return f"{self.manufacturer} {self.name}"

    def adheres_to(
        self,
        substrate: Substrate | str,
    ) -> bool:
        return any(
            a.substrate == substrate and a.rating != "poor" for a in self.adhesion
        )

    @property
    def substrates(
        self,
    ) -> list[Substrate]:
        return [a.substrate for a in self.adhesion if a.rating != "poor"]

    def transmission_at(self, wavelength: Quantity) -> float | None:
        return None if self.transmission is None else self.transmission.at(wavelength)

    @property
    def service_temp_range(self) -> Quantity | None:
        """
        [min, max] in deg_C, or None if either end is unknown
        """

        lo, hi = self.service_temp_min, self.service_temp_max
        if lo is None or hi is None:
            return None
        return [
            lo.to(u.deg_C, equivalencies=u.temperature()).value,
            hi.to(u.deg_C, equivalencies=u.temperature()).value,
        ] * u.deg_C

    @property
    def cheapest_per_volume(self) -> Quantity | None:
        vals: list[Quantity] = [
            p.per_volume for p in self.prices if p.per_volume is not None
        ]
        return min(vals) if vals else None

    def summary(self) -> str:
        """
        Create a summary to be used for printing the details of a single adhesive
        """

        return f"{self.id} ({self.category})\n{self.description}\nCure: {', '.join(sorted(self.cure.mechanisms))}"

    def to_dict(self) -> dict[str, Any]:
        """
        Flat dict for tables / dataframes (values keep their units)
        """

        m: Mechanical = self.mechanical
        t: TransmissionSpectrum | None = self.transmission
        return {
            "id": self.id,
            "category": self.category,
            "cure": "+".join(sorted(self.cure.mechanisms)),
            # "uv_range": self.cure.uv_range,
            # "energy": self.cure.energy_full_cure,
            "glass": self.adheres_to("glass"),
            "metal": self.adheres_to("metal"),
            "plastic": self.adheres_to("plastic"),
            "n_cured": self.refractive_index_cured,
            "T@400nm": None if t is None else t.at(400 * u.nm),
            "cut_on_50pct (nm)": t.cut_on().to(u.nm).value
            if t is not None and t.cut_on() is not None
            else None,
            "viscosity (cP)": self.viscosity.to(u.cP).value
            if self.viscosity is not None
            else None,
            "tensile (MPa)": m.tensile_strength.to(u.MPa).value
            if m.tensile_strength is not None
            else None,
            "modulus (MPa)": m.modulus.to(u.MPa).value
            if m.modulus is not None
            else None,
            "elongation": m.fractional_elongation_at_failure,
            "shore_d": m.hardness_shore_d,
            "temp_range": self.service_temp_range,
            # "price_per_volume": self.cheapest_per_volume,
        }


@dataclass
class AdhesiveCatalogue:
    adhesives: list[Adhesive] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.adhesives)

    def __iter__(self) -> Iterator[Adhesive]:
        return iter(self.adhesives)

    def __add__(self, other: AdhesiveCatalogue) -> AdhesiveCatalogue:
        return AdhesiveCatalogue(adhesives=self.adhesives + other.adhesives)

    @property
    def categories(self) -> list[str]:
        return sorted({a.category for a in self.adhesives})

    @property
    def cure_types(self) -> list[str]:
        return sorted({m for a in self.adhesives for m in a.cure.mechanisms})

    @property
    def adheres_to_materials(self) -> list[str]:
        return sorted({s for a in self.adhesives for s in a.substrates})

    @property
    def min_n(self) -> float | None:
        return min(
            (
                a.refractive_index_cured
                for a in self.adhesives
                if a.refractive_index_cured is not None
            ),
            default=None,
        )

    @property
    def max_n(self) -> float | None:
        return max(
            (
                a.refractive_index_cured
                for a in self.adhesives
                if a.refractive_index_cured is not None
            ),
            default=None,
        )

    @property
    def min_viscosity(self) -> Quantity | None:
        vals: list[Quantity] = [
            a.viscosity.to(u.cP).value
            for a in self.adhesives
            if a.viscosity is not None
        ]
        return min(vals) * u.cP if vals else None

    @property
    def max_viscosity(self) -> Quantity | None:
        vals: list[Quantity] = [
            a.viscosity.to(u.cP).value
            for a in self.adhesives
            if a.viscosity is not None
        ]
        return max(vals) * u.cP if vals else None

    def filter(
        self,
        *,
        # Category, cure and adhesion
        category: str | list[str] | None = None,
        cure: CureMechanism | list[CureMechanism] | None = None,
        adheres_to: Substrate | list[Substrate] | None = None,
        # Cured refractive index
        min_n: float | None = None,
        max_n: float | None = None,
        n_wavelength: Quantity | None = None,
        # Transmission (fractions, 0-1) over the band [min_wl, max_wl]
        min_wl: Quantity = 380 * u.nm,
        max_wl: Quantity = 950 * u.nm,
        min_transmission: float | None = None,
        max_transmission: float | None = None,
        min_transmission_400nm: float | None = None,
        min_average_transmission: float | None = None,
        # Physical
        min_viscosity: Quantity | None = None,
        max_viscosity: Quantity | None = None,
        service_temp_range: Quantity | None = None,
    ) -> AdhesiveCatalogue:
        """
        Return a new catalogue with only the adhesives matching *all* the given criteria

        A criterion left as None is not applied.  An adhesive whose datasheet does not
        give the property being filtered on is excluded.

        category:            e.g. "optical"
        cure:                listed mechanisms must be supported, eg. ["uv", "heat"]
        adheres_to:          every listed substrate must be bonded, eg. "metal"
        min_n, max_n:        cured refractive index limits. With n_wavelength=None the
                             datasheet's nominal cured index is used; with a wavelength
                             (eg. 633 * u.nm) the index is interpolated from the
                             dispersion data - only adhesives with dispersion data pass
        min_transmission:    transmission must stay at or above this across the band
        max_transmission:    transmission must stay at or below this across the band
        min_average_transmission: mean transmission across the band
        min_wl, max_wl:      the band used by the transmission criteria; the
                             transmission data must cover all of it
        max_viscosity:       eg. 1000 * u.cP
        service_temp_range:  [lo, hi] the adhesive must be rated for,
                             eg. [-40, 120] * u.deg_C
        """

        # Check the inputs up front, so a mistake fails quickly and loudly instead of
        # silently matching nothing

        assert min_wl.unit.is_equivalent(u.nm), "min_wl must be a wavelength"
        assert max_wl.unit.is_equivalent(u.nm), "max_wl must be a wavelength"

        if min_wl >= max_wl:
            raise ValueError(f"min_wl ({min_wl}) must be below max_wl ({max_wl})")

        if n_wavelength is not None:
            assert n_wavelength.unit.is_equivalent(u.nm), (
                "n_wavelength must be a wavelength"
            )

        if min_transmission is not None:
            assert 0 <= min_transmission <= 1, (
                "min_transmission must be a fraction between 0 and 1"
            )
        if max_transmission is not None:
            assert 0 <= max_transmission <= 1, (
                "max_transmission must be a fraction between 0 and 1"
            )
        if min_transmission_400nm is not None:
            assert 0 <= min_transmission_400nm <= 1, (
                "min_transmission_400nm must be a fraction between 0 and 1"
            )
        if min_average_transmission is not None:
            assert 0 <= min_average_transmission <= 1, (
                "min_average_transmission must be a fraction between 0 and 1"
            )

        if min_viscosity is not None:
            assert min_viscosity.unit.is_equivalent(u.cP), (
                "min_viscosity must be a viscosity (units of cP or equivalent)"
            )
        if max_viscosity is not None:
            assert max_viscosity.unit.is_equivalent(u.cP), (
                "max_viscosity must be a viscosity (units of cP or equivalent)"
            )

        if service_temp_range is not None:
            assert service_temp_range.unit.is_equivalent(u.deg_C), (
                "service_temp_range must have units of temperature"
            )

            if service_temp_range.shape != (2,):
                raise ValueError("service_temp_range: expected [lo, hi]")

            temp_lo, temp_hi = service_temp_range.to(
                u.deg_C, equivalencies=u.temperature()
            )

        filter_transmission: bool = (
            min_transmission is not None
            or max_transmission is not None
            or min_transmission_400nm is not None
            or min_average_transmission is not None
        )

        if category is not None and not isinstance(category, list):
            category: list[str] = [category]

        if cure is not None and not isinstance(cure, list):
            cure: list[CureMechanism] = [cure]

        if adheres_to is not None and not isinstance(adheres_to, list):
            adheres_to: list[Substrate] = [adheres_to]

        results: list[Adhesive] = []

        for adhesive in self.adhesives:
            if category is not None and adhesive.category not in category:
                continue

            if cure is not None and not adhesive.cure.cures_with(*cure):
                continue

            if adheres_to is not None and not all(
                adhesive.adheres_to(s) for s in adheres_to
            ):
                continue

            if min_n is not None or max_n is not None:
                if n_wavelength is None:
                    n = adhesive.refractive_index_cured
                elif adhesive.dispersion is None:
                    n = None
                else:
                    n = adhesive.dispersion.at(n_wavelength)
                if n is None:
                    continue
                if min_n is not None and n < min_n:
                    continue
                if max_n is not None and n > max_n:
                    continue

            if filter_transmission:
                spectrum: TransmissionSpectrum | None = adhesive.transmission

                if spectrum is None:
                    continue

                t: NDArray | None = spectrum.within(min_wl, max_wl)

                if t is None:  # data does not cover the band
                    continue

                if min_transmission is not None and t.min() < min_transmission:
                    continue

                if max_transmission is not None and t.max() > max_transmission:
                    continue

                spectrum_mean: float | None = spectrum.mean(min_wl, max_wl)

                if min_transmission_400nm is not None:
                    t_400: float | None = spectrum.at(400 * u.nm)

                    if t_400 is None or t_400 < min_transmission_400nm:
                        continue

                if (
                    min_average_transmission is not None
                    and spectrum_mean is not None
                    and spectrum_mean < min_average_transmission
                ):
                    continue

            if min_viscosity is not None and (
                adhesive.viscosity is None or adhesive.viscosity < min_viscosity
            ):
                continue

            if max_viscosity is not None and (
                adhesive.viscosity is None or adhesive.viscosity > max_viscosity
            ):
                continue

            if service_temp_range is not None:
                rated: Quantity | None = adhesive.service_temp_range

                if rated is None or rated[0] > temp_lo or rated[1] < temp_hi:
                    continue

            # If it hasn't violated any of the conditions yet...
            results.append(adhesive)

        return AdhesiveCatalogue(results)

    def to_dicts(self) -> dict[str, list[Any]]:
        """
        Convert the catalogue to a dict of lists, suitable for a DataFrame

        Each adhesive is flattened to a single row, with units preserved.
        """

        out: dict[str, list[Any]] = {}

        for adhesive in self.adhesives:
            row: dict[str, Any] = adhesive.to_dict()

            for k, v in row.items():
                out.setdefault(k, []).append(v)

        return out
