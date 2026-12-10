#! uv run streamlit run

"""
TODO:
  - Tune support structure configuration - button in each row of the table to delete
    that support?
  - For wavelengths outside of the visible range, at the moment the RGB colour is just
    black/grey. In the case of multiple wavelengths, I'd like to use red, green, and
    blue to represent the three wavelengths, but not sure how to handle this if one of
    the wavelengths is still inside visible...
"""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from astropy import units as u
from astropy.units import Quantity
from scipy.interpolate import RegularGridInterpolator

from curved_air.geometry import (
    HEX_FACTOR,
    Circle,
    NullShape,
    Rectangle,
    RegularPolygon,
    Shape,
)
from curved_air.plotting import wavelength_to_rgb
from curved_air.pupils_psfs import (
    PSF,
    BoolArray,
    FloatArray,
    Pupil,
    PupilGrid,
    SampledPupil,
    segmented_telescope,
    telescope,  # noqa: F401
)
from curved_air.type_hinting import ArrayQuantity, ScalarQuantity  # noqa: F401
from curved_air.utils import st_quantity_input
from curved_air.webapp import badges, bmac

if TYPE_CHECKING:
    from numpy.typing import NDArray

SCRIPT_PATH: Path = Path(__file__).parent
DATA_PATH: Path = SCRIPT_PATH / ".." / ".." / "data"

SUPPORT_EXTENT_COLUMN: str = "Extent"
SUPPORT_WIDTH_COLUMN: str = "Width [mm]"
SUPPORT_ANGLE_COLUMN: str = "Angle [deg]"
SUPPORT_EXTENTS: list[str] = ["Radius", "Diameter"]
DEFAULT_SUPPORT_WIDTH: ScalarQuantity = 20 * u.mm
SUPPORT_LENGTH_FACTOR: float = 1.05  # Support length as a multiple of max radius


st.set_page_config(
    page_title="Point Spread Function",
    layout="wide",
)

st.title("Point Spread Function")

with st.expander("About this tool", expanded=False):
    f"""
    This tool generates the idealised diffraction-only point spread function (PSF) for a
    given telescope pupil aperture.



    All code is written by Jake Pember {badges}

    Please get in contact if you have any questions, suggestions, or find any bugs!

    You can also [Buy me a pint](https://buymeacoffee.com/pemberj) if you find this tool
    useful and want to support its development!
    """

    bmac()

settings_column, output_column = st.columns(2)

with settings_column:
    with st.expander("Primary Mirror Geometry", expanded=True):
        st.selectbox(
            "Type",
            options=[
                "Circular",
                "Segmented (hexagonal)",
                "Custom",
            ],
            width=300,
            key="aperture_type",
        )

        match st.session_state["aperture_type"]:
            case "Circular":
                st_quantity_input(
                    "Primary mirror diameter",
                    min_value=0.0,
                    value=1.0,
                    step=0.1,
                    default_unit="m",
                    possible_units=["mm", "cm", "m"],
                    format="%.4g",
                    help="Diameter of the primary mirror aperture",
                    key="primary_diameter",
                )

                primary: Shape = Circle(diameter=st.session_state["primary_diameter"])

            case "Segmented (hexagonal)":
                st_quantity_input(
                    "Segment size",
                    min_value=0.0,
                    value=1.0,
                    step=0.1,
                    default_unit="m",
                    possible_units=["mm", "cm", "m"],
                    format="%.4g",
                    help="Distance across flats of the hexagonal segments",
                    key="segment_size",
                )

                st_quantity_input(
                    "Segment gap size",
                    min_value=0.0,
                    value=10.0,
                    step=0.1,
                    default_unit="mm",
                    possible_units=["mm", "cm", "m"],
                    format="%.4g",
                    help="Gap between adjacent segments",
                    key="segment_gap_size",
                )

                st.number_input(
                    "Number of rings",
                    min_value=1,
                    value=2,
                    step=1,
                    width=300,
                    help="Number of rings of hexagonal segments around the central segment",
                    key="num_rings",
                )

                if st.toggle("Limit to a maximum radius?"):
                    st_quantity_input(
                        "Maximum radius",
                        min_value=0.0,
                        value=10.0,
                        step=0.1,
                        default_unit="m",
                        possible_units=["mm", "cm", "m"],
                        format="%.4g",
                        help="Maximum radius of the primary mirror aperture",
                        key="max_radius",
                    )

                st_quantity_input(
                    "Rotation angle",
                    min_value=0.0,
                    max_value=360.0,
                    value=0.0,
                    step=1.0,
                    default_unit="deg",
                    possible_units=["arcsec", "arcmin", "deg", "rad"],
                    help="Rotation angle of the hexagonal segments (degrees)",
                    key="rotation_angle",
                )

                primary: Shape = segmented_telescope(
                    segment_size=st.session_state["segment_size"],
                    segment_gap_size=st.session_state["segment_gap_size"],
                    num_hexagon_rings=st.session_state["num_rings"],
                    clocking_angle=st.session_state["rotation_angle"],
                    max_radius=st.session_state.get("max_radius"),
                )

            case _:
                st.warning(
                    """Custom apertures are not yet supported. Please select a different
                    aperture type."""
                )

                st.stop()

    with st.expander("Secondary Mirror Geometry", expanded=True):
        st.selectbox(
            "Secondary mirror aperture type",
            options=[
                "Circular",
                "Hexagonal",
                "Custom",
            ],
            width=300,
            key="secondary_aperture_type",
        )

        match st.session_state["secondary_aperture_type"]:
            case "Circular":
                st_quantity_input(
                    "Secondary mirror diameter",
                    min_value=0.0,
                    value=0.2,
                    step=0.1,
                    default_unit="m",
                    possible_units=["mm", "cm", "m"],
                    format="%.4g",
                    help="Diameter of the secondary mirror aperture",
                    key="secondary_diameter",
                )

                if (
                    st.session_state["secondary_diameter"]
                    >= st.session_state["primary_diameter"]
                ):
                    st.warning(
                        "Secondary mirror diameter must be smaller than primary mirror diameter"
                    )

                if st.session_state["secondary_diameter"] == 0.0:
                    secondary: Shape = NullShape()

                else:
                    secondary: Shape = Circle(
                        diameter=st.session_state["secondary_diameter"]
                    )

            case "Hexagonal":
                st_quantity_input(
                    "Secondary mirror size",
                    min_value=0.0,
                    value=0.5,
                    step=0.1,
                    default_unit="m",
                    possible_units=["mm", "cm", "m"],
                    format="%.4g",
                    help="Distance across flats of the hexagonal secondary mirror",
                    key="secondary_size",
                )

                if st.session_state["secondary_size"] == 0.0:
                    secondary: Shape = NullShape()
                else:
                    secondary: Shape = RegularPolygon(
                        num_sides=6,
                        circumradius=(st.session_state["secondary_size"] * HEX_FACTOR)
                        / 2,
                    )

                st_quantity_input(
                    "Rotation angle",
                    min_value=0.0,
                    max_value=360.0,
                    value=0.0,
                    step=1.0,
                    default_unit="deg",
                    possible_units=["arcsec", "arcmin", "deg", "rad"],
                    help="Rotation angle of secondary mirror (degrees)",
                    key="secondary_rotation_angle",
                )

                secondary: Shape = secondary.rotate(
                    st.session_state.get("rotation_angle", 0 * u.deg)
                    + st.session_state["secondary_rotation_angle"]
                )

            case _:
                st.warning(
                    """Custom secondary mirror apertures are not yet supported. Please
                    select a different aperture type."""
                )

                st.stop()

    with st.expander("Support structure", expanded=True):
        if "supports" not in st.session_state:
            st.session_state["supports"] = pd.DataFrame(
                {
                    SUPPORT_EXTENT_COLUMN: pd.Series(dtype="str"),
                    SUPPORT_WIDTH_COLUMN: pd.Series(dtype="float"),
                    SUPPORT_ANGLE_COLUMN: pd.Series(dtype="float"),
                }
            )
            # Bumped whenever the base table is replaced, giving the data editor a fresh
            # key so that its stored edits (relative to the old base table) are dropped
            st.session_state["supports_editor_version"] = 0

        supports_table: pd.DataFrame = st.session_state["supports"]

        if not supports_table.empty:
            supports_table: pd.DataFrame = st.data_editor(
                supports_table,
                column_config={
                    SUPPORT_EXTENT_COLUMN: st.column_config.SelectboxColumn(
                        options=SUPPORT_EXTENTS,
                        required=True,
                        help=(
                            """Radius supports run from the centre to just beyond the
                            edge of the primary, diameter supports span the whole
                            aperture."""
                        ),
                    ),
                    SUPPORT_WIDTH_COLUMN: st.column_config.NumberColumn(
                        min_value=0.0,
                        step=1.0,
                        format="%.4g",
                        required=True,
                        help="Width of the support",
                    ),
                    SUPPORT_ANGLE_COLUMN: st.column_config.NumberColumn(
                        min_value=0.0,
                        max_value=360.0,
                        step=1.0,
                        format="%.4g",
                        required=True,
                        help="Rotation angle, anticlockwise from the +x axis",
                    ),
                },
                num_rows="delete",
                hide_index=True,
                width="stretch",
                key=f"supports_editor_{st.session_state['supports_editor_version']}",
            )

        def add_support(current_table: pd.DataFrame) -> None:
            """
            Commit any edits made in the data editor, then append a new default support.
            Default angles step by 90 degrees, so repeated clicks build up a cross.
            """
            new_angle: float = (90 * len(current_table)) % 360
            new_row = pd.DataFrame(
                {
                    SUPPORT_EXTENT_COLUMN: [SUPPORT_EXTENTS[0]],
                    SUPPORT_WIDTH_COLUMN: [DEFAULT_SUPPORT_WIDTH.to_value(u.mm)],
                    SUPPORT_ANGLE_COLUMN: [new_angle],
                }
            )
            st.session_state["supports"] = pd.concat(
                [current_table, new_row], ignore_index=True
            )
            st.session_state["supports_editor_version"] += 1

        def clear_all_supports() -> None:
            """Clear all supports from the table."""
            st.session_state["supports"] = pd.DataFrame(
                {
                    SUPPORT_EXTENT_COLUMN: pd.Series(dtype="str"),
                    SUPPORT_WIDTH_COLUMN: pd.Series(dtype="float"),
                    SUPPORT_ANGLE_COLUMN: pd.Series(dtype="float"),
                }
            )
            st.session_state["supports_editor_version"] += 1

        button_cols = st.columns(3)

        with button_cols[0]:
            st.button(
                "Add support",
                icon=":material/add:",
                on_click=add_support,
                args=(supports_table,),
            )

        with button_cols[1]:
            st.button(
                "Clear all supports",
                icon=":material/delete:",
                on_click=clear_all_supports,
                type="secondary",
            )

        with button_cols[2]:
            ...
            # I'd like to be able to delete individual supports

        # Length of each support: just beyond the edge of the primary, so that the
        # support is guaranteed to fully cut through the aperture
        support_length: ScalarQuantity = primary.max_radius * SUPPORT_LENGTH_FACTOR

        supports: Shape = NullShape()

        for row in supports_table.dropna().itertuples(index=False):
            extent, width_mm, angle_deg = row
            if width_mm <= 0:
                continue

            width: ScalarQuantity = width_mm * u.mm

            if extent == "Radius":
                support: Shape = Rectangle(
                    width=support_length, height=width
                ).translate(dx=support_length / 2)
            else:
                support: Shape = Rectangle(width=2 * support_length, height=width)

            supports: Shape = supports | support.rotate(angle_deg * u.deg)

    with st.expander("Wavelength", expanded=True):
        if st.toggle(
            "Use multiple wavelengths?", value=False, key="use_multiple_wavelengths"
        ):
            st_quantity_input(
                "Wavelength 1",
                min_value=0.0,
                value=486.13,
                step=1.0,
                default_unit="nm",
                possible_units=["nm", "um", "mm"],
                format="%.5g",
                help="Wavelength of light for PSF calculation",
                key="wavelength_1",
            )

            st_quantity_input(
                "Wavelength 2",
                min_value=0.0,
                value=587.56,
                step=10.0,
                default_unit="nm",
                possible_units=["nm", "um", "mm"],
                format="%.5g",
                help="Wavelength of light for PSF calculation",
                key="wavelength_2",
            )

            st_quantity_input(
                "Wavelength 3",
                min_value=0.0,
                value=656.27,
                step=10.0,
                default_unit="nm",
                possible_units=["nm", "um", "mm"],
                format="%.5g",
                help="Wavelength of light for PSF calculation",
                key="wavelength_3",
            )

        else:
            st_quantity_input(
                "Wavelength",
                min_value=0.0,
                value=587.56,
                step=10.0,
                default_unit="nm",
                possible_units=["nm", "um", "mm"],
                format="%.5g",
                help="Wavelength of light for PSF calculation",
                key="wavelength",
            )

            st.toggle(
                "Display PSF with wavelength colour?",
                value=True,
                key="colour_psf",
            )

    # with st.expander("PSF Sampling", expanded=True):
    #     ...

    with st.expander("Display options", expanded=True):
        # Compute an appropriate FOV depending on telescope max radius
        if st.session_state["use_multiple_wavelengths"]:
            wavelength_to_use: ScalarQuantity = min(
                st.session_state[f"wavelength_{i}"] for i in (1, 2, 3)
            )
        else:
            wavelength_to_use: ScalarQuantity = st.session_state["wavelength"]

        if st.session_state["aperture_type"] == "Segmented (hexagonal)":
            diameter_to_use: ScalarQuantity = (
                st.session_state["segment_size"] + st.session_state["segment_gap_size"]
            ) * (2 * st.session_state["num_rings"] + 1)

        elif st.session_state["aperture_type"] == "Circular":
            diameter_to_use: ScalarQuantity = st.session_state["primary_diameter"]

        airy_radius: float = (
            1.22 * ((wavelength_to_use / diameter_to_use).si.value) * u.radian
        ).to(u.arcsec)

        default_fov: ScalarQuantity = 12 * airy_radius

        subcols = st.columns(2)

        with subcols[0]:
            st_quantity_input(
                "PSF Plot Field of View",
                min_value=0.0,
                value=float(default_fov.value),
                step=0.1,
                format="%.2f",
                default_unit="arcsec",
                possible_units=["arcsec", "arcmin", "deg"],
                key="psf_fov",
            )

        with subcols[1]:
            st.metric("Airy disk radius", f"{airy_radius:.2f}")

        st.toggle("Display PSF with log scale?", value=False, key="log_psf")

geometry: Shape = primary - secondary - supports
pupil = Pupil(geometry)
grid = PupilGrid(npix=1024, extent=geometry.max_radius * 8)
sampled_pupil: SampledPupil = pupil.sample(grid)

if st.session_state["use_multiple_wavelengths"]:
    wavelengths: list[ScalarQuantity] = [
        st.session_state[f"wavelength_{i}"] for i in (1, 2, 3)
    ]
else:
    wavelengths: list[ScalarQuantity] = [st.session_state["wavelength"]]

psfs: list[PSF] = [sampled_pupil.psf(wavelength=wl) for wl in wavelengths]

MAX_COMPOSITE_PIXELS: int = 1024
LOG_SCALE_FLOOR: float = 1e-4  # Lowest normalised intensity shown on log scales

with output_column:

    def display_image(
        image: FloatArray,
        x: FloatArray,
        y: FloatArray,
        half_width: ScalarQuantity | float,
        axis_title: str,
        title: str,
        colorbar_title: str = "Intensity",
        colormap: str | None = None,
        log_scale: bool = False,
    ) -> go.Figure:
        """
        Display a square plotly chart with `image` on coordinates `x`, `y`, cropped to
        +/- half_width. Cropping before plotting keeps the payload sent to the browser
        small, since the full sampled grids are much larger than the region shown.
        """

        if isinstance(half_width, Quantity):
            if half_width.unit.is_equivalent(u.arcsec):
                half_width: float = half_width.to(u.arcsec).value
            elif half_width.unit.is_equivalent(u.m):
                half_width: float = half_width.to(u.m).value

        x_mask: BoolArray = np.abs(x) <= half_width
        y_mask: BoolArray = np.abs(y) <= half_width

        if colormap is None:
            colormap = "gray"

        elif colormap == "wavelength":
            r, g, b = wavelength_to_rgb(st.session_state["wavelength"])

            colormap: list[list[int | str]] = [
                [0, "black"],
                [1, f"rgb({r * 255:.0f}, {g * 255:.0f}, {b * 255:.0f})"],
            ]

        if log_scale:
            image: NDArray = np.clip(image, LOG_SCALE_FLOOR, None)
            image: NDArray = np.log10(image)
            colorbar_title = f"{colorbar_title} (log scale)"

        fig = px.imshow(
            image[np.ix_(y_mask, x_mask)],
            x=x[x_mask],
            y=y[y_mask],
            origin="lower",
            color_continuous_scale=colormap,
            aspect="equal",
        )

        fig.update_layout(
            title=title,
            xaxis_title=axis_title,
            yaxis_title=axis_title,
            coloraxis_colorbar_title=colorbar_title,
        )

        return fig

    def display_psf_composite(
        psfs: list[PSF],
        half_width: ScalarQuantity | float,
        title: str,
        log_scale: bool = False,
    ) -> go.Figure:
        """
        Overlay several monochromatic PSFs to display an RGB image, each tinted with the
        correct colour accoring to wavelength.

        Each PSF lives on its own angular grid (theta = lambda * f), so they are first
        resampled onto a common spatial grid spanning +/- half_width, at the sampling of
        the finest (shortest-wavelength) PSF.
        """

        if isinstance(half_width, Quantity):
            half_width: float = half_width.to(u.arcsec).value

        finest_pixel_scale: float = min(
            psf.pixel_scale.to(u.arcsec).value for psf in psfs
        )
        npix: int = min(
            int(np.ceil(2 * half_width / finest_pixel_scale)) + 1,
            MAX_COMPOSITE_PIXELS,
        )
        axis: FloatArray = np.linspace(-half_width, half_width, npix)
        yy, xx = np.meshgrid(axis, axis, indexing="ij")

        rgb: FloatArray = np.zeros((npix, npix, 3))

        for psf in psfs:
            interpolator = RegularGridInterpolator(
                (psf.y.to(u.arcsec).value, psf.x.to(u.arcsec).value),
                psf.intensity,
                bounds_error=False,
                fill_value=0.0,
            )
            colour: FloatArray = np.asarray(wavelength_to_rgb(psf.wavelength))
            rgb += interpolator((yy, xx))[..., np.newaxis] * colour

        # Scale the brightest channel to 1, preserving the relative colour balance
        if (peak := rgb.max()) > 0:
            rgb /= peak

        if log_scale:
            # Log-stretch each pixel's brightness (its max channel) from
            # [LOG_SCALE_FLOOR, 1] onto [0, 1], then rescale all three channels by the
            # same factor. Applying log10 per channel instead would shift the hues.
            brightness: FloatArray = rgb.max(axis=-1, keepdims=True)
            clipped: FloatArray = np.clip(brightness, LOG_SCALE_FLOOR, None)
            stretched: FloatArray = 1 - np.log10(clipped) / np.log10(LOG_SCALE_FLOOR)
            rgb *= np.divide(
                stretched,
                brightness,
                out=np.zeros_like(brightness),
                where=brightness > 0,
            )

        fig = px.imshow(
            (rgb * 255).round().astype(np.uint8),
            x=axis,
            y=axis,
            origin="lower",
            aspect="equal",
        )

        # Dummy traces purely to give a legend mapping colours to wavelengths
        for psf in psfs:
            r, g, b = wavelength_to_rgb(psf.wavelength)
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker={
                        "size": 10,
                        "symbol": "square",
                        "color": f"rgb({r * 255:.0f}, {g * 255:.0f}, {b * 255:.0f})",
                    },
                    name=f"{psf.wavelength.to(u.nm):.1f}",
                )
            )

        fig.update_layout(
            title=title,
            xaxis_title="Angular position [arcsec]",
            yaxis_title="Angular position [arcsec]",
            showlegend=True,
        )

        return fig

    st.plotly_chart(
        display_image(
            sampled_pupil.amplitude,
            x=grid.x.to(u.m).value,
            y=grid.y.to(u.m).value,
            half_width=geometry.max_radius,
            axis_title="Pupil position [m]",
            colorbar_title="Amplitude",
            title="Pupil",
        ),
        width="stretch",
    )

    if st.session_state["use_multiple_wavelengths"]:
        psf_figure: go.Figure = display_psf_composite(
            psfs,
            half_width=st.session_state["psf_fov"],
            title="PSF",
            log_scale=st.session_state["log_psf"],
        )
    else:
        psf: PSF = psfs[0]
        psf_figure: go.Figure = display_image(
            psf.intensity,
            x=psf.x.to(u.arcsec).value,
            y=psf.y.to(u.arcsec).value,
            half_width=st.session_state["psf_fov"],
            axis_title="Angular position [arcsec]",
            title="PSF",
            colormap="wavelength" if st.session_state["colour_psf"] else None,
            log_scale=st.session_state["log_psf"],
        )

    st.plotly_chart(psf_figure, width="stretch")
