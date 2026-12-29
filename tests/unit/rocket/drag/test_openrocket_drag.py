from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rocketpy import NoseCone, Rocket
from rocketpy.rocket.drag.openrocket_drag import OpenRocketDrag

REFERENCE_CSV = (
    Path(__file__).parents[3]
    / "fixtures"
    / "openrocket"
    / "calisto_openrocket_26_11_drag.csv"
)

RADIUS = 0.0635
NOSE_LENGTH = 0.5583
BODY_TUBE_LENGTH = 1.915


def build_reference_rocket(orientation="tail_to_nose"):
    """Rocket with the geometry of calisto_reference_26.11.ork.
    The origin of the coordinate system is at the aft end of the body tube."""

    sign = 1 if orientation == "tail_to_nose" else -1
    rocket = Rocket(
        radius=RADIUS,
        mass=14.4,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=sign * 1.0,
        coordinate_system_orientation=orientation,
    )
    rocket.add_body_tube(length=BODY_TUBE_LENGTH, position=sign * BODY_TUBE_LENGTH)
    rocket.add_nose(
        length=NOSE_LENGTH,
        kind="von karman",
        position=sign * (BODY_TUBE_LENGTH + NOSE_LENGTH),
    )
    rocket.add_trapezoidal_fins(
        n=4,
        root_chord=0.12,
        tip_chord=0.06,
        span=0.11,
        sweep_length=0.06,
        position=sign * 0.12,
    )
    return rocket


@pytest.fixture(name="reference_drag")
def fixture_reference_drag():
    """OpenRocketDrag of the OpenRocket reference rocket."""
    return OpenRocketDrag(build_reference_rocket())


def test_geometry(reference_drag):
    """Checks the length, radius and components read from the rocket."""
    assert reference_drag.length == pytest.approx(BODY_TUBE_LENGTH + NOSE_LENGTH)
    assert reference_drag.max_radius == pytest.approx(RADIUS)
    assert reference_drag.reference_area == pytest.approx(np.pi * RADIUS**2)
    assert len(reference_drag.body_components) == 2
    assert len(reference_drag.fin_sets) == 1


def test_geometry_does_not_depend_on_orientation():
    """Both coordinate system orientations give the same rocket length."""
    tail_to_nose = OpenRocketDrag(build_reference_rocket("tail_to_nose"))
    nose_to_tail = OpenRocketDrag(build_reference_rocket("nose_to_tail"))
    assert tail_to_nose.length == pytest.approx(nose_to_tail.length)


def test_length_reynolds(reference_drag):
    """Reynolds number scales with the ratio of length to diameter."""
    expected = 1e6 * reference_drag.length / (2 * RADIUS)
    assert reference_drag.length_reynolds(1e6) == pytest.approx(expected)


@pytest.mark.parametrize("row", range(0, 394, 25))
def test_friction_drag_matches_openrocket(reference_drag, row):
    """Compares the friction drag with OpenRocket 26.11.beta.01."""
    reference = pd.read_csv(REFERENCE_CSV).iloc[row]
    result = reference_drag.friction_drag(reference["mach"], reference["reynolds"])
    assert result == pytest.approx(reference["cd_friction"], abs=1e-3)


@pytest.mark.parametrize("orientation", ["tail_to_nose", "nose_to_tail"])
def test_body_components_sorted_from_nose(orientation):
    """The nose cone comes frist, whatever the coordinate system orientation
    and even if it was added the body tube."""
    drag = OpenRocketDrag(build_reference_rocket(orientation))
    assert isinstance(drag.body_components[0][1], NoseCone)


def test_base_area(reference_drag):
    """The nose cone is covered by the body tube and the body tube exposes its whole aft end."""
    assert reference_drag.base_areas == pytest.approx([0.0, np.pi * RADIUS**2])


@pytest.mark.parametrize("row", range(0, 394, 25))
def test_base_drag_matches_openrocket(reference_drag, row):
    """Compares the base drag with OpenRocket 26.11.beta.01."""
    reference = pd.read_csv(REFERENCE_CSV).iloc[row]
    result = reference_drag.base_drag(reference["mach"])
    assert result == pytest.approx(reference["cd_base"], abs=1e-3)


@pytest.mark.parametrize("row", range(0, 394, 25))
def test_friction_plus_base_drag_matches_openrocket(reference_drag, row):
    """The sum of friction and base drag matches OpenRocket."""
    reference = pd.read_csv(REFERENCE_CSV).iloc[row]
    result = reference_drag.friction_drag(
        reference["mach"], reference["reynolds"]
    ) + reference_drag.base_drag(reference["mach"])
    expected = reference["cd_friction"] + reference["cd_base"]
    assert result == pytest.approx(expected, abs=2e-3)


def test_base_drag_nozzle_exit_area(reference_drag):
    """The nozzle exit area lowers the base drag by base_cd * area / A_ref."""
    mach, nozzle = 0.5, 0.002
    reduction = 0.12 + 0.13 * mach**2
    reduction *= nozzle / reference_drag.reference_area
    assert reference_drag.base_drag(mach, nozzle) == pytest.approx(
        reference_drag.base_drag(mach) - reduction
    )


def test_call_uses_diameter_reynolds(reference_drag):
    """The 7-argument call converts the diameter Reynolds number to the length
    Reynolds number before computing the drag."""
    length_reynolds = 2e7
    diameter_reynolds = length_reynolds * 2 * RADIUS / reference_drag.length
    expected = (
        reference_drag.friction_drag(0.5, length_reynolds)
        + reference_drag.pressure_drag(0.5)
        + reference_drag.base_drag(0.5)
    )
    assert reference_drag(0, 0, 0.5, diameter_reynolds, 0, 0, 0) == pytest.approx(
        expected
    )


def test_to_function_has_seven_inputs(reference_drag):
    """The Function returned can be used as a Rocket drag input."""
    function = reference_drag.to_function()
    assert function.__dom_dim__ == 7


def test_rocket_without_body_raises():
    """A rocket with no body components cannot have its drag computed."""
    rocket = Rocket(
        radius=RADIUS,
        mass=14.4,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
    )
    with pytest.raises(ValueError):
        OpenRocketDrag(rocket)


@pytest.mark.parametrize("row", range(0, 394, 25))
def test_pressure_drag_matches_openrocket(reference_drag, row):
    """Compares the pressure drag with OpenRocket 26.11.beta.01."""
    reference = pd.read_csv(REFERENCE_CSV).iloc[row]
    result = reference_drag.pressure_drag(reference["mach"])
    assert result == pytest.approx(reference["cd_pressure"], abs=1e-3)


@pytest.mark.parametrize("row", range(0, 394, 25))
def test_total_drag_matches_openrocket(reference_drag, row):
    """The total drag coefficient matches OpenRocket 26.11.beta.01."""
    reference = pd.read_csv(REFERENCE_CSV).iloc[row]
    result = (
        reference_drag.friction_drag(reference["mach"], reference["reynolds"])
        + reference_drag.pressure_drag(reference["mach"])
        + reference_drag.base_drag(reference["mach"])
    )
    assert result == pytest.approx(reference["cd"], abs=2e-3)
