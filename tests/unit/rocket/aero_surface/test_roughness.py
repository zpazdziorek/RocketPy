import pytest

from rocketpy.rocket.aero_surface.aero_surface import DEFAULT_ROUGHNESS

SURFACE_FIXTURES = [
    "calisto_body_tube",
    "calisto_nose_cone",
    "calisto_tail",
    "calisto_trapezoidal_fins",
    "calisto_trapezoidal_fin",
    "elliptical_fin_set",
    "calisto_elliptical_fin",
    "calisto_free_form_fins",
    "calisto_free_form_fin",
]

@pytest.mark.parametrize("fixture_name", SURFACE_FIXTURES)
def test_default_roughness(request, fixture_name):
    """Checks that every surface uses the default roughness when none is given."""
    surface = request.getfixturevalue(fixture_name)
    assert surface.roughness == pytest.approx(DEFAULT_ROUGHNESS)

@pytest.mark.parametrize("fixture_name", SURFACE_FIXTURES)
def test_roughness_to_dict_from_dict(request, fixture_name):
    """Checks that the custom roughness survives a to_dict / from_dict round tip."""
    surface = request.getfixturevalue(fixture_name)
    surface.roughness = 20e-6

    restored = type(surface).from_dict(surface.to_dict())

    assert restored.roughness == pytest.approx(20e-6)

@pytest.mark.parametrize("fixture_name", SURFACE_FIXTURES)
def test_from_dict_without_roughness_key(request, fixture_name):
    """Checks that dictionaries saved before roughness existed still load,
    falling back to the default roughness."""
    surface = request.getfixturevalue(fixture_name)
    old_data = {
        key: value
        for key, value in surface.to_dict().items()
        if "roughness" not in key
    }

    restored = type(surface).from_dict(old_data)
    assert restored.roughness == pytest.approx(DEFAULT_ROUGHNESS)

def test_rocket_add_methods_pass_roughness(calisto_motorless):
    """Checks that the Rocket.add_* methods forward roughnessto the surfaces."""
    rocket = calisto_motorless
    nose = rocket.add_nose(
        length=0.55829, kind="vonKarman", position=1.278, roughness=1e-6
    )
    tail = rocket.add_tail(
        top_radius=0.0635,
        bottom_radius=0.0435,
        length=0.06,
        position=-1.194656,
        roughness=2e-6,
    )
    trapezoidal = rocket.add_trapezoidal_fins(
        n=4, 
        root_chord=0.12, 
        tip_chord=0.06,
        span=0.11,
        position=-1.04956,
        roughness=3e-6,
    )
    elliptical = rocket.add_elliptical_fins(
        n=4, root_chord=0.12, span=0.11, position=-1.04956, roughness=4e-6
    )
    free_form = rocket.add_free_form_fins(
        n=4,
        shape_points=[(0, 0), (0.08, 0.1), (0.12, 0)],
        position=-1.04956,
        roughness=5e-6,
    )

    assert nose.roughness == pytest.approx(1e-6)
    assert tail.roughness == pytest.approx(2e-6)
    assert trapezoidal.roughness == pytest.approx(3e-6)
    assert elliptical.roughness == pytest.approx(4e-6)
    assert free_form.roughness == pytest.approx(5e-6)
