#! uv run streamlit run

"""
curved_air

webapp

coatings

This app provides a frontend to explore and compare optical coatings that are available
from different manufacturers. So far, I include several (not yet all) of the coatings
available on off-the-shelf optics from Edmund Optics and Thorlabs.

TODO:
    - Add more coatings that I have data for (not proprietary stuff, make sure it's
    advertised by the manufacturer)
    - Allow the user to upload CSV files with coating curves
    - Maybe a companion app: thin-film coating designer/optimiser: with a maximum number
    of layers (to limit server utilisation), optimise a coating stack for reflectivity
    at given wavelengths. Export the coating curve in a format that can be uploaded to
    the coating explorer/comparison app.
"""

from __future__ import annotations

from itertools import cycle
from typing import TYPE_CHECKING

import streamlit as st
from astropy import units as u
from plotly import graph_objects as go
from plotly import io as pio
from plotly.colors import hex_to_rgb

from curved_air.coatings import (
    EDMUND_OPTICS_AR_BROAD,
    EDMUND_OPTICS_AR_NARROW,
    EDMUND_OPTICS_HR_BROAD,
    EDMUND_OPTICS_HR_NARROW,
    THORLABS_AR_BROAD,
    THORLABS_AR_NARROW,
    THORLABS_HR_BROAD,
    THORLABS_HR_NARROW,
    Coating,
    ComplexIndexMaterial,
    McPeak_Ag,
    McPeak_Al,
    McPeak_Au,
    ReflectanceResult,
    Sytchkova_Cr,
    thin_film_reflectance,
)
from curved_air.utils import st_quantity_input
from curved_air.webapp import badges, bmac

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from curved_air.type_hinting import ArrayQuantity

st.set_page_config(
    page_title="Coating Explorer",
    layout="wide",
)

st.header("Coating Explorer", anchor=False)

with st.expander("About this tool", expanded=False):
    f"""
    Use this tool to visualise and compare various optical coatings. A number of
    standard commercial coatings available from Edmund Optics and Thorlabs are included,
    or you can input your own data.

    All code is written by Jake Pember {badges}

    Please get in contact if you have any questions, suggestions, or find any bugs!

    You can also [Buy me a pint](https://buymeacoffee.com/pemberj) if you find this tool
    useful and want to support its development!
    """

    bmac()

selected_ar_broad_coatings: list[Coating] = []
selected_ar_narrow_coatings: list[Coating] = []
selected_hr_broad_coatings: list[Coating] = []
selected_hr_narrow_coatings: list[Coating] = []

tabs_col, plot_col = st.columns([2, 3])

with tabs_col:
    ar_tab, hr_tab, complex_tab = st.tabs(
        [
            "AR Coatings",
            "HR Coatings",
            "Metallic Coatings with Complex Refractive Indices",
        ],
        on_change="rerun",
    )

    if ar_tab.open:
        with ar_tab:
            st.subheader("Anti-Reflection (AR) Coatings", anchor=False)

            st.multiselect(
                "Select broadband AR coatings to compare",
                options=EDMUND_OPTICS_AR_BROAD + THORLABS_AR_BROAD,
                format_func=lambda coating: f"{coating.name}",
                wrap=True,
                on_change="rerun",
                key="selected_ar_broad_coatings",
            )

            st.multiselect(
                "Select narrowband AR coatings to compare",
                options=EDMUND_OPTICS_AR_NARROW + THORLABS_AR_NARROW,
                format_func=lambda coating: f"{coating.name}",
                wrap=True,
                on_change="rerun",
                key="selected_ar_narrow_coatings",
            )

    if hr_tab.open:
        with hr_tab:
            st.subheader("High-Reflectivity (HR) Coatings", anchor=False)

            st.multiselect(
                "Select broadband HR coatings to compare",
                options=EDMUND_OPTICS_HR_BROAD + THORLABS_HR_BROAD,
                format_func=lambda coating: f"{coating.name}",
                wrap=True,
                on_change="rerun",
                key="selected_hr_broad_coatings",
            )

            st.multiselect(
                "Select narrowband HR coatings to compare",
                options=EDMUND_OPTICS_HR_NARROW + THORLABS_HR_NARROW,
                format_func=lambda coating: f"{coating.name}",
                wrap=True,
                on_change="rerun",
                key="selected_hr_narrow_coatings",
            )

    if complex_tab.open:
        with complex_tab:
            st.subheader(
                "Metallic coatings with Complex Refractive Indices",
                anchor=False,
            )

            complex_materials: list[ComplexIndexMaterial] = [
                McPeak_Ag,
                McPeak_Al,
                McPeak_Au,
                Sytchkova_Cr,
            ]

            st.multiselect(
                "Select coatings to compare",
                options=complex_materials,
                format_func=lambda material: f"{material.name}",
                wrap=True,
                on_change="rerun",
                key="selected_complex_materials",
            )

            incidence_material_options: dict[str, float | None] = {
                "Air": 1.0,
                "Glass (n=1.5)": 1.5,
                "Custom 1": 1.2,
                "Custom 2": 1.7,
            }

            st.multiselect(
                "Incidence material",
                options=incidence_material_options,
                default=["Air"],
                on_change="rerun",
                key="selected_incidence_materials",
            )

            subcols = st.columns(2)
            subcols[0].number_input(
                "Custom incidence refractive index 1",
                min_value=0.0,
                value=st.session_state.get(
                    "custom_incidence_refractive_index_1",
                    incidence_material_options["Custom 1"],
                ),
                step=0.1,
                width=300,
                disabled="Custom 1"
                not in st.session_state["selected_incidence_materials"],
                key="custom_incidence_refractive_index_1",
            )

            subcols[1].number_input(
                "Custom incidence refractive index 2",
                min_value=0.0,
                value=st.session_state.get(
                    "custom_incidence_refractive_index_2",
                    incidence_material_options["Custom 2"],
                ),
                step=0.1,
                width=300,
                disabled="Custom 2"
                not in st.session_state["selected_incidence_materials"],
                key="custom_incidence_refractive_index_2",
            )

            st_quantity_input(
                "Angle of Incidence",
                min_value=0.0,
                max_value=90.0,
                value=45.0,
                step=1.0,
                default_unit="deg",
                possible_units=["deg", "rad"],
                help="Angle of incidence of the incoming light on the coating",
                key="angle_of_incidence",
            )

    with st.container(horizontal_alignment="center"):  # noqa: SIM117
        with st.container(width=500):
            st_quantity_input(
                "Minimum Wavelength",
                value=380.0,
                min_value=0.0,
                step=10.0,
                possible_units=["Å", "nm", "µm"],
                default_unit="nm",
                format="%.5g",
                key="min_wavelength",
            )

            st_quantity_input(
                "Maximum Wavelength",
                value=900.0,
                min_value=0.0,
                step=10.0,
                possible_units=["Å", "nm", "µm"],
                default_unit="nm",
                format="%.5g",
                key="max_wavelength",
            )

with plot_col:
    # Make a plotly plot
    fig = go.Figure()

    min_y_in_range: float = 1.0
    max_y_in_range: float = 0.0

    if ar_tab.open or hr_tab.open:
        if ar_tab.open:
            selected_coatings: list[Coating] = st.session_state.get(
                "selected_ar_broad_coatings", []
            ) + st.session_state.get("selected_ar_narrow_coatings", [])

        elif hr_tab.open:
            selected_coatings: list[Coating] = st.session_state.get(
                "selected_hr_broad_coatings", []
            ) + st.session_state.get("selected_hr_narrow_coatings", [])

        for coating in selected_coatings:
            range_mask = (coating.wavelengths >= st.session_state["min_wavelength"]) & (
                coating.wavelengths <= st.session_state["max_wavelength"]
            )

            try:
                candidate_max_y: float = max(coating.reflectivity[range_mask])
            except ValueError:
                continue

            try:
                candidate_min_y: float = min(coating.reflectivity[range_mask])
            except ValueError:
                continue

            if candidate_min_y < min_y_in_range:
                min_y_in_range: float = candidate_min_y

            if candidate_max_y > max_y_in_range:
                max_y_in_range: float = candidate_max_y

            fig.add_trace(
                trace=go.Scatter(
                    x=coating.wavelengths.to(u.nm),
                    y=coating.reflectivity,
                    mode="lines",
                    hovertemplate=f"{coating.name.split('(')[0]}<br />"
                    + "%{y:.4g}<extra></extra>",
                    name=f"{coating.name}",
                )
            )

    elif complex_tab.open:
        # Assign colours ourselves (rather than letting plotly do it at render time) so
        # the S/P fill can use a transparent version of its main line's colour
        line_colors = cycle(pio.templates["plotly_dark"].layout.colorway)

        for coating_material in st.session_state["selected_complex_materials"]:
            wls: ArrayQuantity = coating_material.wavelengths

            incidence_materials: list[ComplexIndexMaterial] = []

            for incidence_material in st.session_state["selected_incidence_materials"]:
                if incidence_material == "Air":
                    incidence_materials.append(
                        ComplexIndexMaterial(
                            name="Air",
                            wavelengths=wls,
                            refractive_index_n=1.0,
                            refractive_index_k=0.0,
                        )
                    )

                elif incidence_material == "Glass (n=1.5)":
                    incidence_materials.append(
                        ComplexIndexMaterial(
                            name="Glass",
                            wavelengths=wls,
                            refractive_index_n=1.5,
                            refractive_index_k=0.0,
                        )
                    )

                elif incidence_material == "Custom 1":
                    incidence_materials.append(
                        ComplexIndexMaterial(
                            name="Custom 1",
                            wavelengths=wls,
                            refractive_index_n=st.session_state[
                                "custom_incidence_refractive_index_1"
                            ],
                            refractive_index_k=0.0,
                        )
                    )

                elif incidence_material == "Custom 2":
                    incidence_materials.append(
                        ComplexIndexMaterial(
                            name="Custom 2",
                            wavelengths=wls,
                            refractive_index_n=st.session_state[
                                "custom_incidence_refractive_index_2"
                            ],
                            refractive_index_k=0.0,
                        )
                    )

                else:
                    st.warning(f"Unknown incidence material: {incidence_material}")

            for incidence_material in incidence_materials:
                result: ReflectanceResult = thin_film_reflectance(
                    wls=wls,
                    aoi=st.session_state["angle_of_incidence"],
                    incident_material=incidence_material,
                    substrate_material=coating_material,
                )

                range_mask: NDArray = (
                    result.wls >= st.session_state["min_wavelength"]
                ) & (result.wls <= st.session_state["max_wavelength"])

                try:
                    candidate_max_ys: tuple[float, float, float] = (
                        max(result.R[0][range_mask]),
                        max(result.Rs[0][range_mask]),
                        max(result.Rp[0][range_mask]),
                    )
                except ValueError:
                    continue

                try:
                    candidate_min_ys: tuple[float, float, float] = (
                        min(result.R[0][range_mask]),
                        min(result.Rs[0][range_mask]),
                        min(result.Rp[0][range_mask]),
                    )
                except ValueError:
                    continue

                for candidate_min_y in candidate_min_ys:
                    if candidate_min_y < min_y_in_range:
                        min_y_in_range: float = candidate_min_y.value

                for candidate_max_y in candidate_max_ys:
                    if candidate_max_y > max_y_in_range:
                        max_y_in_range: float = candidate_max_y.value

                line_color: str = next(line_colors)
                r, g, b = hex_to_rgb(line_color)
                fill_color: str = f"rgba({r}, {g}, {b}, 0.2)"

                fig.add_trace(
                    trace=go.Scatter(
                        x=result.wls.to(u.nm).value,
                        y=result.R[0],
                        mode="lines",
                        line={"color": line_color},
                        hovertemplate=f"{coating_material.name} on {incidence_material.name}"
                        + "<br />%{y:.4g}<extra></extra>",
                        name=f"{coating_material.name} on {incidence_material.name}",
                    )
                )

                # Fill between the S and P polarisation curves
                fig.add_trace(
                    trace=go.Scatter(
                        x=result.wls.to(u.nm).value,
                        y=result.Rs[0],
                        mode="lines",
                        hoverinfo="skip",
                        showlegend=False,
                        line={"color": "rgba(0, 0, 0, 0.0)"},  # Invisible line
                    )
                )

                fig.add_trace(
                    trace=go.Scatter(
                        x=result.wls.to(u.nm).value,
                        y=result.Rp[0],
                        mode="lines",
                        hoverinfo="skip",
                        fill="tonexty",
                        fillcolor=fill_color,
                        showlegend=False,
                        line={"color": "rgba(0, 0, 0, 0.0)"},  # Invisible line
                    )
                )

    fig.update_layout(
        title="",
        xaxis_title="Wavelength (nm)",
        xaxis_range=[
            st.session_state["min_wavelength"].to(u.nm).value,
            st.session_state["max_wavelength"].to(u.nm).value,
        ],
        yaxis_title="Reflectivity",
        yaxis_range=[max(min_y_in_range, 0), min(max_y_in_range * 1.1, 1.0)],
        template="plotly_dark",
        height=800,
        hovermode="x",
        legend={"yanchor": "top", "y": 0.99, "xanchor": "right", "x": 0.99},
    )

    fig.update_xaxes(
        showspikes=True,
        spikecolor="white",
        spikesnap="cursor",
        spikemode="across",
    )

    st.plotly_chart(
        fig,
        width="stretch",
        on_select="rerun",
        selection_mode="points",
        key="ar_coating_plot",
    )
