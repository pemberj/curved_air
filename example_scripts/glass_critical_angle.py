"""
A simple script demonstrating the use of the GlassCatalogue class to retrieve glass
data, and using the refractive index values of this glass to plot the critical angle
(the angle under which total internal reflection occurs) as a function of wavelength.
"""

from typing import TYPE_CHECKING

import numpy as np
from astropy import units as u
from matplotlib import pyplot as plt

from curved_air.glass import Glass, GlassCatalogue
from curved_air.plotting import plot_style

if TYPE_CHECKING:
    from curved_air.type_hinting import ArrayQuantity

plt.style.use(plot_style)


def main() -> None:

    gc: GlassCatalogue = GlassCatalogue(["Misc", "Schott", "Ohara"])

    glasses: list[Glass] = [
        gc["F_SILICA"],
        gc["N-BK7"],
        gc["S-FPL51"],
        gc["K10"],
        gc["F2"],
        gc["S-LAL18"],
        gc["S-LAH97"],
    ]

    wls: ArrayQuantity = np.linspace(350, 950, 100) * u.nm

    _fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax: plt.Axes = axs[0]

    for g in glasses:
        ax.plot(wls, g.n(wls), label=f"{g.name}")

    ax.set_ylabel("Refractive Index")
    ax.legend()

    ax: plt.Axes = axs[1]

    for g in glasses:
        ax.plot(wls, (np.arcsin(1 / g.n(wls)) * u.rad).to(u.deg), label=f"{g.name}")

    ax.axhline(y=45, color="k", linestyle="--", alpha=0.5)

    ax.set_ylabel("Critical angle $\\theta_{c}$ [degrees]")
    ax.legend()

    plt.show()


if __name__ == "__main__":
    main()
