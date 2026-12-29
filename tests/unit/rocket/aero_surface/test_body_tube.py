import numpy as np
import pytest

from rocketpy import BodyTube
from rocketpy.rocket.aero_surface.aero_surface import DEFAULT_ROUGHNESS


def test_body_tube_wetted_area(calisto_body_tube):
    """Checks that the wetted area equals 2 * pi * radius * length."""
    body_tube = calisto_body_tube
    expected = 2 * np.pi * body_tube.radius * body_tube.length
    assert body_tube.wetted_area == pytest.approx(expected)


def test_body_tube_fineness_ratio(calisto_body_tube):
    """Checks that the fineness ratio equals length / diameter."""
    body_tube = calisto_body_tube
    expected = body_tube.length / (2 * body_tube.radius)
    assert body_tube.fineness_ratio == pytest.approx(expected)


def test_body_tube_default_roughness(calisto_body_tube):
    """Checks that the default roughness is used when none is given."""
    assert calisto_body_tube.roughness == pytest.approx(DEFAULT_ROUGHNESS)


@pytest.mark.parametrize("mach", [0.0, 0.5, 0.9, 1.5, 3.0])
def test_body_tube_has_no_lift(calisto_body_tube, mach):
    """Checks that a body tube generates no lift at any Mach number."""
    assert calisto_body_tube.clalpha(mach) == pytest.approx(0.0)
    assert calisto_body_tube.cl(0.1, mach) == pytest.approx(0.0)


def test_body_tube_center_of_pressure(calisto_body_tube):
    """Checks that the center of pressure is at the middle of the tube."""
    body_tube = calisto_body_tube
    assert body_tube.cp == pytest.approx((0, 0, body_tube.length / 2))


def test_body_tube_to_dict_from_dict(calisto_body_tube):
    """Checks that a body tube survives a to_dict / from_dict round trip."""
    original = calisto_body_tube
    restored = BodyTube.from_dict(original.to_dict())

    assert restored.length == pytest.approx(original.length)
    assert restored.radius == pytest.approx(original.radius)
    assert restored.rocket_radius == pytest.approx(original.rocket_radius)
    assert restored.roughness == pytest.approx(original.roughness)
    assert restored.name == original.name
