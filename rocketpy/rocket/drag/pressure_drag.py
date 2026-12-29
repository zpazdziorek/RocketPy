"""Pressure drag following the OpenRocket 26.11 Barrowman model
(BarrowmanDragCalculator.calculatePressureCD and calculateStagnationCD,
SymmetricComponentCalc.calculatePressureCD and FinSetCalc.calculatePressureCD
from tag release-26.11.beta.01)."""

import numpy as np


def stagnation_pressure_coefficient(mach):
    """Pressure coefficient at a stagnation point, used for blunt
    forward-facing surfaces such as square fin leading edges.

    Parameters
    ----------
    mach : float
        Free stream Mach number.

    Returns
    -------
    float
        Stagnation pressure drag coefficient, referenced to the frontal area
        of the blunt surface.
    """
    if mach <= 1:
        return 0.85 * (1 + mach**2 / 4 + mach**4 / 40)
    else:
        return 0.85 * (1.84 - 0.76 / mach**2 + 0.166 / mach**4 + 0.035 / mach**6)


def rounded_leading_edge_coefficient(mach):
    """Pressure drag coefficient of a rounded fin leading edge, perpendicular
    to the flow.

    Parameters
    ----------
    mach : float
        Free stream Mach number.

    Returns
    -------
    float
        Leading edge pressure drag coefficient, referenced to the leading edge
        frontal area.
    """
    if mach < 0.9:
        return (1 - mach**2) ** -0.417 - 1
    if mach < 1:
        return 1 - 1.785 * (mach - 0.9)
    return 1.214 - 0.502 / mach**2 + 0.1095 / mach**4


def fin_leading_edge_drag(
    mach,
    stagnation_cd,
    cross_section,
    leading_edge_angle,
    span,
    thickness,
    n,
    reference_area,
):
    """Pressure drag coefficient of the leading edges of a fin set, referenced
    to the rocket reference area.

    Parameters
    ----------
    mach : float
        Free stream Mach number.
    stagnation_cd : float
        Stagnation pressure coefficient from
        ``stagnation_pressure_coefficient``.
    cross_section : str
        Fin cross section: "square" (blunt leading edge, stagnation pressure),
        "rounded" or "airfoil" (rounded leading edge).
    leading_edge_angle : float
        Sweep angle of the leading edge, measured from the direction
        perpendicular to the rocket axis, in radians.
    span : float
        Fin span, in meters.
    thickness : float
        Fin thickness, in meters.
    n : int
        Number of fins.
    reference_area : float
        Rocket reference area, in square meters.

    Returns
    -------
    float
        Leading edge pressure drag coefficient of the fin set.

    Raises
    ------
    ValueError
        If the cross section is not one of "square", "rounded" or "airfoil".
    """
    if cross_section == "square":
        cd = stagnation_cd
    elif cross_section in ("rounded", "airfoil"):
        cd = rounded_leading_edge_coefficient(mach)
    else:
        raise ValueError(
            f"Invalid fin cross section '{cross_section}'. "
            "Must be 'square', 'rounded' or 'airfoil'."
        )
    return cd * np.cos(leading_edge_angle) ** 2 * span * thickness * n / reference_area
