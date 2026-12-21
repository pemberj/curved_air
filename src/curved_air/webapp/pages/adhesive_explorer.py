#! uv run streamlit run

"""
Adhesive Explorer

"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from astropy import units as u

from curved_air.adhesives import Adhesive, AdhesiveCatalogue, CureMechanism, Substrate
from curved_air.adhesives.io import load_all
from curved_air.plotting import plot_style, wavelength_to_rgb, wl_to_hex  # noqa: F401
from curved_air.utils import st_quantity_input
from curved_air.webapp import badges, bmac

if TYPE_CHECKING:
    from curved_air.type_hinting import ArrayQuantity, ScalarQuantity

ADHESIVE_DATA_PATH: Path = Path(__file__).parent / ".." / ".." / "adhesives" / "data"

# Find folders (= manufacturers) in that path
ADHESIVE_CATALOGUES: dict[str, Path] = {
    p.stem.title(): p for p in ADHESIVE_DATA_PATH.iterdir() if p.is_dir()
}


st.set_page_config(
    page_title="Adhesive Explorer",
    layout="wide",
)


st.header("Adhesive Explorer", anchor=False)

with st.expander("About this tool", expanded=False):
    f"""
    This tool allows querying, inspection, and filtering of optical adhesives. Choose a
    catalogue (manufacturer) of adhesives from the sidebar. The list of adhesives can be
    filtered by various parameters. Select one or more adhesives to view their
    properties in more detail and compare their optical transmission curves.

    NOTE: At the time of writing, only the Norland adhesive catalogue is available. I
    aim to include more catalogues in the future.

    All code is written by Jake Pember {badges}

    Please get in contact if you have any questions, suggestions, or find any bugs!

    You can also [Buy me a pint](https://buymeacoffee.com/pemberj) if you find this tool
    useful and want to support its development!
    """

    bmac()

# Interface
with st.sidebar:
    working_catalogue = AdhesiveCatalogue()

    base_catalogues: list[str] = st.multiselect(
        "Select base catalogue(s)",
        options=list(ADHESIVE_CATALOGUES.keys()),
        default=["Norland"],
        help="""Choose one or more catalogues from which to start""",
    )

    if base_catalogues:
        for catalogue in base_catalogues:
            working_catalogue += AdhesiveCatalogue(
                adhesives=load_all(ADHESIVE_CATALOGUES[catalogue])
            )

    st.metric("Adhesives in working catalogue", f"{len(working_catalogue)}")

    with st.expander("Filter adhesives", expanded=True):
        category: list[str] = st.multiselect(
            "Category",
            options=list(working_catalogue.categories),
            default=["optical"],
            help="""Filter adhesives by category""",
        )

        cure: list[CureMechanism] = st.multiselect(
            "Cure type",
            options=list(working_catalogue.cure_types),
            help="""Filter adhesives by cure type""",
        )  # ty:ignore[invalid-assignment]

        adheres_to: list[Substrate] = st.multiselect(
            "Adheres to",
            options=list(working_catalogue.adheres_to_materials),
            default=["glass"],
            help="""Filter adhesives by what they adhere to""",
        )  # ty:ignore[invalid-assignment]

        min_t_400: float | None = st.number_input(
            "Min T@400nm",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            format="%.3g",
            help="""Filter adhesives by minimum transmission at 400 nm""",
        )

        catalogue_min_n: float | None = working_catalogue.min_n
        catalogue_max_n: float | None = working_catalogue.max_n

        min_max_n: tuple[float | None, float | None] = st.slider(
            "Refractive index range",
            min_value=catalogue_min_n or 1.0,
            max_value=catalogue_max_n or 2.0,
            value=(catalogue_min_n or 1.0, catalogue_max_n or 2.0),
            step=0.01,
            format="%.3g",
            help="""Filter adhesives by refractive index range""",
            key="min_max_n_input",
        )

        catalogue_min_viscosity: float | None = working_catalogue.min_viscosity.value
        catalogue_max_viscosity: float | None = working_catalogue.max_viscosity.value

        min_viscosity = None
        max_viscosity = None

        min_max_viscosity: tuple[float | None, float | None] = st.slider(
            "Viscosity range (cP)",
            min_value=catalogue_min_viscosity or 0.0,
            max_value=catalogue_max_viscosity or 100000.0,
            value=(catalogue_min_viscosity or 0.0, catalogue_max_viscosity or 100000.0),
            step=100.0,
            format="%.3g",
            help="""Filter adhesives by viscosity range""",
            key="min_max_viscosity_input",
        )

        if min_max_viscosity[0] is not None:
            min_viscosity: ScalarQuantity = min_max_viscosity[0] * u.cP
            max_viscosity: ScalarQuantity = min_max_viscosity[1] * u.cP

        working_catalogue: AdhesiveCatalogue = working_catalogue.filter(
            category=category if category else None,
            cure=cure if cure else None,
            adheres_to=adheres_to if adheres_to else None,
            min_transmission_400nm=min_t_400 if min_t_400 is not None else None,
            min_n=min_max_n[0] if min_max_n[0] is not None else None,
            max_n=min_max_n[1] if min_max_n[1] is not None else None,
            min_viscosity=min_viscosity,
            max_viscosity=max_viscosity,
        )

        st.metric("Adhesives after filtering", f"{len(working_catalogue)}")

if not working_catalogue:
    with st.container(horizontal_alignment="center"):
        st.info(
            """Please select or upload one or more base catalogues to view and filter
            the catalogue contents."""
        )
    st.stop()

if len(working_catalogue) == 0:
    with st.container(horizontal_alignment="center"):
        st.warning(
            """No adhesives match the selected filtering criteria. Please adjust the
            filters to view adhesives' details."""
        )
    st.stop()

df: pd.DataFrame = pd.DataFrame(data=working_catalogue.to_dicts())

if "selected_adhesives" not in st.session_state:
    st.session_state["selected_adhesives"]: list[Adhesive] = []

st.session_state["selection_state"] = {
    "selection": {
        "rows": [
            df.index.get_loc(df[df["id"] == g.id].index[0])
            for g in st.session_state["selected_adhesives"]
        ],
        "columns": [],
        "cells": [],
    }
}

event = st.dataframe(
    df,
    on_select="rerun",
    selection_mode="multi-row",
    height=500,
)

st.session_state["selected_indices"]: list = (
    event.selection.rows if event.selection else []
)

st.session_state["selected_adhesives"]: list[Adhesive] = [
    working_catalogue.adhesives[i] for i in st.session_state["selected_indices"]
]

if not st.session_state["selected_adhesives"]:
    with st.container(horizontal_alignment="center"):
        st.info(
            """You can select one or more glasses from the table above to view their
            properties and dispersion/transmission curves.""",
            width=600,
        )
    st.stop()

single_selection = (
    st.session_state["selected_adhesives"][0]
    if len(st.session_state["selected_adhesives"]) == 1
    else None
)

if single_selection:
    # Display more info
    st.text(single_selection.summary())


# Plot transmission and refractive index curves for selected adhesives

_, *cols, _ = st.columns(4)

with cols[0]:
    min_wl: ScalarQuantity = st_quantity_input(
        "Min λ",
        min_value=0.0,
        value=350.0,
        step=1.0,
        possible_units=["nm", "µm"],
        default_unit="nm",
        format="%.5g",
        key="min_wl_input",
    ).to(u.nm)

with cols[1]:
    max_wl: ScalarQuantity = st_quantity_input(
        "Max λ",
        min_value=0.0,
        value=450.0,
        step=1.0,
        possible_units=["nm", "µm"],
        default_unit="nm",
        format="%.5g",
        key="max_wl_input",
    ).to(u.nm)

plot_wls: ArrayQuantity = np.linspace(min_wl.value, max_wl.value, 100) * u.nm

fig: go.Figure = go.Figure()

for a in st.session_state["selected_adhesives"]:
    transmission = a.transmission.at(plot_wls)

    fig.add_trace(
        trace=go.Scatter(x=plot_wls, y=transmission, mode="lines", name=f"{a.id}")
    )

fig.update_layout(
    title="Adhesive transmission spectrum",
    xaxis_title="Wavelength (nm)",
    yaxis_title="Transmision",
    template="plotly_dark",
    height=500,
)

st.plotly_chart(fig)
