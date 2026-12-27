"""Skin friction drag following the OpenRocket 26.11 Barrowman model 
(BarrowmanDragCalculator, SymmetricComponentCalc and FinSetCalc)."""

import numpy as np
from scipy.integrate import trapezoid

# Mach number range where subsonic and supersonic corrections are blended.
_BLEND_START_MACH = 0.9
_BLEND_END_MACH = 1.1


def _blend(mach, subsonic_value, supersonic_value):
    """Linearly blend a subsonic and a supersonic value between Mach 0.9 and
    1.1, returning the subsonic value below and the supersonic value above.

    Parameters
    ----------
    mach : float
        Free stream Mach number.
    subsonic_value : float
        Value used for Mach numbers below 0.9.
    supersonic_value : float
        Value used for Mach numbers above 1.1.

    Returns
    -------
    float
        Blended value.
    """
    if mach < _BLEND_START_MACH:
        return subsonic_value
    if mach > _BLEND_END_MACH:
        return supersonic_value
    weight = (mach - _BLEND_START_MACH) / (_BLEND_END_MACH - _BLEND_START_MACH)
    return supersonic_value * weight + subsonic_value * (1 - weight)


def turbulent_friction_coefficient(mach, reynolds):
    """Skin friction coefficient of a smooth surface with a fully turbulent
    boundary layer, including the compressibility correction.

    Parameters
    ----------
    mach : float
        Free stream Mach number.
    reynolds : float
        Reynolds number based on the rocket's total length.

    Returns
    -------
    float
        Skin friction coefficient.
    """
    if reynolds < 1.0e4:
        cf = 1.48e-2
    else:
        cf = 1.0 / (1.50 * np.log(reynolds) - 5.6) ** 2

    # The blend uses the subsonic correction evaluated at the current Mach
    # number, exactly as OpenRocket does.
    subsonic_correction = 1 - 0.1 * mach**2
    supersonic_correction = 1 / (1 + 0.15 * mach**2) ** 0.58
    return cf * _blend(mach, subsonic_correction, supersonic_correction)


def roughness_correction(mach):
    """Compressibility correction applied to the roughness-limited skin
    friction coefficient.

    Parameters
    ----------
    mach : float
        Free stream Mach number.

    Returns
    -------
    float
        Correction factor.
    """
    if mach < _BLEND_START_MACH:
        return 1 - 0.1 * mach**2
    if mach > _BLEND_END_MACH:
        return 1 / (1 + 0.18 * mach**2)
    subsonic_end = 1 - 0.1 * _BLEND_START_MACH**2
    supersonic_start = 1 / (1 + 0.18 * _BLEND_END_MACH**2)
    return _blend(mach, subsonic_end, supersonic_start)


def roughness_limited_friction_coefficient(mach, roughness, length):
    """Skin friction coefficient limited by surface roughness.

    Parameters
    ----------
    mach : float
        Free stream Mach number.
    roughness : float
        Average surface roughness height of the component, in meters.
    length : float
        Total aerodynamic length of the rocket, in meters.

    Returns
    -------
    float
        Roughness-limited skin friction coefficient.
    """
    return 0.032 * (roughness / length) ** 0.2 * roughness_correction(mach)


def friction_coefficient(mach, reynolds, roughness, length):
    """Skin friction coefficient of a single component: the larger of the
    turbulent and the roughness-limited coefficients.

    Parameters
    ----------
    mach : float
        Free stream Mach number.
    reynolds : float
        Reynolds number based on the rocket's total length.
    roughness : float
        Average surface roughness height of the component, in meters.
    length : float
        Total aerodynamic length of the rocket, in meters.

    Returns
    -------
    float
        Skin friction coefficient of the component.
    """
    return max(
        turbulent_friction_coefficient(mach, reynolds),
        roughness_limited_friction_coefficient(mach, roughness, length),
    )


def nose_cone_wetted_area(nose_cone, n_points=2001):
    """Wetted area of a nose cone, integrated from its radius profile.

    Parameters
    ----------
    nose_cone : rocketpy.NoseCone
        Nose cone whose ``y_nosecone`` gives the radius along its length.
    n_points : int, optional
        Number of points used in the numerical integration. Default is 2001.

    Returns
    -------
    float
        Wetted area in square meters.
    """
    x = np.linspace(0, nose_cone.length, n_points)
    radius = np.array([nose_cone.y_nosecone(xi) for xi in x])
    slope = np.gradient(radius, x)
    return trapezoid(2 * np.pi * radius * np.sqrt(1 + slope**2), x)


def body_friction_correction(body_length, max_radius):
    """Body fineness correction 1 + 1 / (2 * fineness_ratio), where the
    fineness ratio is the body length divided by its maximum diameter.

    Parameters
    ----------
    body_length : float
        Total length of the body components (nose, tubes, transitions), in
        meters.
    max_radius : float
        Largest radius of the body components, in meters.

    Returns
    -------
    float
        Correction factor applied to the body friction drag.
    """
    fineness_ratio = body_length / (2 * max_radius)
    return 1 + 1 / (2 * fineness_ratio)


def trapezoidal_mean_aerodynamic_chord(root_chord, tip_chord):
    """Mean aerodynamic chord of a trapezoidal fin.

    Parameters
    ----------
    root_chord : float
        Fin root chord, in meters.
    tip_chord : float
        Fin tip chord, in meters.

    Returns
    -------
    float
        Mean aerodynamic chord, in meters.
    """
    total = root_chord + tip_chord
    return 2 / 3 * (total - root_chord * tip_chord / total)


def body_friction_drag(cf_values, wetted_areas, reference_area, correction):
    """Friction drag coefficient of the body components (nose cone, body
    tubes, transitions).

    Parameters
    ----------
    cf_values : list of float
        Skin friction coefficient of each body component.
    wetted_areas : list of float
        Wetted area of each body component, in square meters.
    reference_area : float
        Rocket reference area, in square meters.
    correction : float
        Body fineness correction from ``body_friction_correction``.

    Returns
    -------
    float
        Friction drag coefficient of the body.
    """
    total = sum(cf * area for cf, area in zip(cf_values, wetted_areas))
    return correction * total / reference_area


def fin_friction_drag(
    cf, thickness, mean_aerodynamic_chord, fin_area, n, reference_area
):
    """Friction drag coefficient of a fin set.

    Parameters
    ----------
    cf : float
        Skin friction coefficient of the fins.
    thickness : float
        Fin thickness, in meters.
    mean_aerodynamic_chord : float
        Fin mean aerodynamic chord, in meters.
    fin_area : float
        Planform area of a single fin (one side), in square meters.
    n : int
        Number of fins.
    reference_area : float
        Rocket reference area, in square meters.

    Returns
    -------
    float
        Friction drag coefficient of the fin set.
    """
    thickness_correction = 1 + 2 * thickness / mean_aerodynamic_chord
    return cf * thickness_correction * 2 * fin_area * n / reference_area
