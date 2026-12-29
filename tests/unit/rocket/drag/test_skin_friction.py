from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rocketpy import NoseCone
from rocketpy.rocket.drag.skin_friction import (
    body_friction_correction,
    body_friction_drag,
    fin_friction_drag,
    friction_coefficient,
    nose_cone_wetted_area,
    roughness_limited_friction_coefficient,
    trapezoidal_mean_aerodynamic_chord,
    turbulent_friction_coefficient,
)

REFERENCE_CSV = (
    Path(__file__).parents[3]
    / "fixtures"
    / "openrocket"
    / "calisto_openrocket_26_11_drag.csv"
)

# Geometry of calisto_reference_26.11.ork
RADIUS = 0.0635
NOSE_LENGTH = 0.5583
BODY_TUBE_LENGTH = 1.915
ROCKET_LENGTH = NOSE_LENGTH + BODY_TUBE_LENGTH
ROOT_CHORD, TIP_CHORD, SPAN = 0.12, 0.06, 0.11
FIN_THICKNESS = 0.003
N_FINS = 4
ROUGHNESS = 60e-6


def test_turbulent_friction_coefficient_low_reynolds():
    """Below Re = 1e4 OpenRocket uses a constant coefficient."""
    assert turbulent_friction_coefficient(0.0, 5e3) == pytest.approx(1.48e-2)


def test_turbulent_friction_coefficient_incompressible():
    """At Mach 0 there is no compressibility correction."""
    reynolds = 1e7
    expected = 1 / (1.5 * np.log(reynolds) - 5.6) ** 2
    assert turbulent_friction_coefficient(0.0, reynolds) == pytest.approx(expected)


@pytest.mark.parametrize("mach", [0.5, 0.95, 1.0, 1.05, 2.0])
def test_turbulent_friction_coefficient_decreases_with_mach(mach):
    """Compressibility always reduces the friction coefficient."""
    assert turbulent_friction_coefficient(mach, 1e7) < turbulent_friction_coefficient(
        0.0, 1e7
    )


def test_turbulent_friction_coefficient_is_continuous_at_blend_limits():
    """The subsonic and supersonic branches join smoothly at Mach 0.9 and 1.1."""
    for mach in (0.9, 1.1):
        below = turbulent_friction_coefficient(mach - 1e-9, 1e7)
        above = turbulent_friction_coefficient(mach + 1e-9, 1e7)
        assert below == pytest.approx(above, rel=1e-6)


def test_roughness_limited_friction_coefficient():
    """Checks the roughness-limited coefficient at Mach 0."""
    expected = 0.032 * (ROUGHNESS / ROCKET_LENGTH) ** 0.2
    assert roughness_limited_friction_coefficient(
        0.0, ROUGHNESS, ROCKET_LENGTH
    ) == pytest.approx(expected)


def test_friction_coefficient_takes_larger_value():
    """A rough surface is limited by roughness, a mirror finish is not."""
    reynolds = 1e7
    turbulent = turbulent_friction_coefficient(0.3, reynolds)
    rough = friction_coefficient(0.3, reynolds, 500e-6, ROCKET_LENGTH)
    mirror = friction_coefficient(0.3, reynolds, 0.0, ROCKET_LENGTH)
    assert rough > turbulent
    assert mirror == pytest.approx(turbulent)


def test_nose_cone_wetted_area_conical():
    """For a cone the wetted area is pi * r * sqrt(r**2 + L**2)."""
    nose_cone = NoseCone(length=0.5, kind="conical", base_radius=0.1, rocket_radius=0.1)
    expected = np.pi * 0.1 * np.sqrt(0.1**2 + 0.5**2)
    assert nose_cone_wetted_area(nose_cone) == pytest.approx(expected, rel=1e-4)


def test_body_friction_correction():
    """Checks the fineness correction for a 1 m long, 0.1 m diameter body."""
    assert body_friction_correction(1.0, 0.05) == pytest.approx(1.05)


def test_trapezoidal_mean_aerodynamic_chord_rectangle():
    """A rectangular fin has a mean aerodynamic chord equal to its chord."""
    assert trapezoidal_mean_aerodynamic_chord(0.1, 0.1) == pytest.approx(0.1)


def calisto_friction_drag(mach, reynolds):
    """Friction drag of the OpenRocket reference rocket."""
    reference_area = np.pi * RADIUS**2
    nose_cone = NoseCone(
        length=NOSE_LENGTH,
        kind="von karman",
        base_radius=RADIUS,
        rocket_radius=RADIUS,
    )
    cf = friction_coefficient(mach, reynolds, ROUGHNESS, ROCKET_LENGTH)

    body = body_friction_drag(
        cf_values=[cf, cf],
        wetted_areas=[
            nose_cone_wetted_area(nose_cone),
            2 * np.pi * RADIUS * BODY_TUBE_LENGTH,
        ],
        reference_area=reference_area,
        correction=body_friction_correction(ROCKET_LENGTH, RADIUS),
    )
    fins = fin_friction_drag(
        cf=cf,
        thickness=FIN_THICKNESS,
        mean_aerodynamic_chord=trapezoidal_mean_aerodynamic_chord(
            ROOT_CHORD, TIP_CHORD
        ),
        fin_area=(ROOT_CHORD + TIP_CHORD) / 2 * SPAN,
        n=N_FINS,
        reference_area=reference_area,
    )
    return body + fins


@pytest.mark.parametrize("row", range(0, 394, 25))
def test_friction_drag_matches_openrocket(row):
    """Compares the friction drag with OpenRocket 26.11.beta.01 for the
    calisto_reference_26.11.ork rocket."""
    reference = pd.read_csv(REFERENCE_CSV).iloc[row]
    result = calisto_friction_drag(reference["mach"], reference["reynolds"])
    assert result == pytest.approx(reference["cd_friction"], abs=1e-3)
