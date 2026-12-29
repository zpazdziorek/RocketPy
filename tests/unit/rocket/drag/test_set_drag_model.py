import pytest

from rocketpy import Rocket
from rocketpy.rocket.drag.openrocket_drag import OpenRocketDrag

from .test_openrocket_drag import RADIUS, build_reference_rocket

MACH = 0.5
DIAMETER_REYNOLDS = 1e6


def test_rocket_has_no_drag_model_by_default():
    """A rocket uses the drag curves from its constructor unless a drag model
    is set."""
    rocket = build_reference_rocket()
    assert rocket.drag_model is None
    assert rocket.power_off_drag_by_mach(MACH) == pytest.approx(0.5)


def test_set_drag_model_returns_model():
    """set_drag_model creates, stores and returns an OpenRocketDrag."""
    rocket = build_reference_rocket()
    drag_model = rocket.set_drag_model()
    assert isinstance(drag_model, OpenRocketDrag)
    assert rocket.drag_model is drag_model


@pytest.mark.parametrize("attribute", ["power_off_drag_7d", "power_on_drag_7d"])
def test_set_drag_model_replaces_drag(attribute):
    """Both drag functions are computed by the drag model afterwards."""
    rocket = build_reference_rocket()
    drag_model = rocket.set_drag_model()
    drag = getattr(rocket, attribute)
    assert drag(0, 0, MACH, DIAMETER_REYNOLDS, 0, 0, 0) == pytest.approx(
        drag_model(0, 0, MACH, DIAMETER_REYNOLDS, 0, 0, 0)
    )


def test_set_drag_model_unknown_name():
    """An unknown drag model name raises a ValueError."""
    rocket = build_reference_rocket()
    with pytest.raises(ValueError):
        rocket.set_drag_model("rasaero")


def test_set_drag_model_without_body():
    """A rocket without body components cannot use a drag model."""
    rocket = Rocket(
        radius=RADIUS,
        mass=14.4,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
    )
    with pytest.raises(ValueError):
        rocket.set_drag_model()


def test_adding_surface_updates_drag_model():
    """Surfaces added after set_drag_model update the drag automatically."""
    rocket = build_reference_rocket()
    drag_model = rocket.set_drag_model()
    length_before = drag_model.length
    drag_before = rocket.power_off_drag_7d(0, 0, MACH, DIAMETER_REYNOLDS, 0, 0, 0)

    # A second body tube below the first one makes the rocket longer
    rocket.add_body_tube(length=0.5, position=0)

    assert drag_model.length == pytest.approx(length_before + 0.5)
    assert (
        rocket.power_off_drag_7d(0, 0, MACH, DIAMETER_REYNOLDS, 0, 0, 0) > drag_before
    )


def test_update_drag_model_after_changing_surface():
    """update_drag_model reads the new geometry of an existing surface."""
    rocket = build_reference_rocket()
    drag_model = rocket.set_drag_model()
    body_tube = drag_model.body_components[1][1]
    wetted_area_before = drag_model.body_components[1][2]

    body_tube.length = 2 * body_tube.length
    rocket.update_drag_model()

    assert drag_model.body_components[1][2] == pytest.approx(2 * wetted_area_before)


def test_update_drag_model_without_model():
    """update_drag_model does nothing when no drag model is set."""
    rocket = build_reference_rocket()
    rocket.update_drag_model()
    assert rocket.drag_model is None
