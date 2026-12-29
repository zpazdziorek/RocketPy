"""Base drag following the OpenRocket 26.11 Barrowman model
(BarrowmanDragCalculator.calculateBaseCD and FinSetCalc.calculateComponentBaseCD
from tag release-26.11.beta.01)."""

import numpy as np

_TRAILING_EDGE_FACTORS = {"square": 1.0, "rounded": 0.5, "airfoil": 0.0}


def base_drag_coefficient(mach):
    """Base drag coefficient of a blunt aft-facing surface, before scaling
    by its area.

    Parameters
    ----------
    mach : float
        Free stream Mach number.

    Returns
    -------
    float
        Base drag coefficient, referenced to the base area itself.
    """
    if mach <= 1:
        return 0.12 + 0.13 * mach**2
    return 0.25 / mach


def body_base_area(aft_radius, next_fore_radius):
    """Exposed aft-facing area of a body component (nose cone, body tube or
    tail), i.e. the part of its aft end not covered by the next component.

    Parameters
    ----------
    aft_radius : float
        Radius of the aft end of the component, in meters.
    next_fore_radius : float
        Radius of the fore end of the next body component behind it, in
        meters. Use 0 if the component is the last one of the rocket.

    Returns
    -------
    float
        Base area in square meters. Zero if the next component is as wide as
        or wider than this one.
    """
    if next_fore_radius >= aft_radius:
        return 0.0
    return np.pi * (aft_radius**2 - next_fore_radius**2)


def body_base_drag(base_cd, base_area, reference_area, nozzle_exit_area=0.0):
    """Base drag coefficient of a body component, referenced to the rocket
    reference area.

    Parameters
    ----------
    base_cd : float
        Base drag coefficient from ``base_drag_coefficient``.
    base_area : float
        Base area of the component from ``body_base_area``, in square meters.
    reference_area : float
        Rocket reference area, in square meters.
    nozzle_exit_area : float, optional
        Area of the thrusting motor nozzle exit, in square meters. It is
        removed from the base area, since the exhaust fills that region. Only
        applies to the last body component. Default is 0.

    Returns
    -------
    float
        Base drag coefficient of the component.
    """
    return base_cd * (base_area - min(nozzle_exit_area, base_area)) / reference_area


def fin_base_drag(base_cd, cross_section, span, thickness, n, reference_area):
    """Base drag coefficient of the trailing edges of a fin set, referenced
    to the rocket reference area.

    Parameters
    ----------
    base_cd : float
        Base drag coefficient from ``base_drag_coefficient``.
    cross_section : str
        Fin cross section: "square" (full base drag), "rounded" (half of it)
        or "airfoil" (no base drag).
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
        Base drag coefficient of the fin set.

    Raises
    ------
    KeyError
        If the cross section is not one of "square", "rounded" or "airfoil".
    """
    factor = _TRAILING_EDGE_FACTORS[cross_section]
    return base_cd * factor * span * thickness * n / reference_area
