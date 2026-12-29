import pytest

from rocketpy.rocket.aero_surface.fins._base_fin import (
    DEFAULT_FIN_CROSS_SECTION,
    DEFAULT_FIN_THICKNESS,
    FIN_CROSS_SECTIONS,
)

FIX_FIXTURES = [
    "calisto_trapezoidal_fins",
    "calisto_trapezoidal_fin",
    "elliptical_fin_set",
    "calisto_elliptical_fin",
    "calisto_free_form_fins",
    "calisto_free_form_fin",
]


@pytest.mark.parametrize("fixture_name", FIX_FIXTURES)
def test_default_thickness_and_cross_section(request, fixture_name):
    """Checks that fins use the OpenRocket defaults when none are given."""
    fins = request.getfixturevalue(fixture_name)
    assert fins.thickness == pytest.approx(DEFAULT_FIN_THICKNESS)
    assert fins.cross_section == DEFAULT_FIN_CROSS_SECTION


@pytest.mark.parametrize("fixture_name", FIX_FIXTURES)
def test_thickness_and_cross_section_to_dict_from_dict(request, fixture_name):
    """Checks that custom values survive a to_dict/ from_dict round trip."""
    fins = request.getfixturevalue(fixture_name)
    fins.thickness = 0.005
    fins.cross_section = "airfoil"

    restored = type(fins).from_dict(fins.to_dict())

    assert restored.thickness == pytest.approx(0.005)
    assert restored.cross_section == "airfoil"


@pytest.mark.parametrize("fixture_name", FIX_FIXTURES)
def test_from_dict_without_thickness_and_cross_section(request, fixture_name):
    """Checks that dictionaries saved before these parameters existed still
    load, falling back to the defaults."""
    fins = request.getfixturevalue(fixture_name)
    old_data = {
        key: value
        for key, value in fins.to_dict().items()
        if key not in ("thickness", "cross_section")
    }

    restored = type(fins).from_dict(old_data)

    assert restored.thickness == pytest.approx(DEFAULT_FIN_THICKNESS)
    assert restored.cross_section == DEFAULT_FIN_CROSS_SECTION


@pytest.mark.parametrize("cross_section", ["Rounded", "ROUNDED", "rounded"])
def test_cross_section_is_case_insensitive(calisto_trapezoidal_fins, cross_section):
    """Checks that the cross section name is stored in lowercase."""
    calisto_trapezoidal_fins.cross_section = cross_section
    assert calisto_trapezoidal_fins.cross_section == "rounded"


@pytest.mark.parametrize("cross_section", FIN_CROSS_SECTIONS)
def test_all_supported_cross_sections(calisto_trapezoidal_fins, cross_section):
    """Checks that every supported cross section is accepted."""
    calisto_trapezoidal_fins.cross_section = cross_section
    assert calisto_trapezoidal_fins.cross_section == cross_section


@pytest.mark.parametrize("cross_section", ["triangle", "", 1, None])
def test_invalid_cross_section_raises(calisto_trapezoidal_fins, cross_section):
    """Checks that unsupported cross sections raise a ValueError."""
    with pytest.raises(ValueError):
        calisto_trapezoidal_fins.cross_section = cross_section


def test_invalid_cross_section_in_constructor_raises(calisto_motorless):
    """Checks that an unsuported cross section is rejected at creation."""
    with pytest.raises(ValueError):
        calisto_motorless.add_trapezoidal_fins(
            n=4,
            root_chord=0.12,
            tip_chord=0.06,
            span=0.11,
            position=-1.04956,
            cross_section="triangle",
        )


def test_rocket_add_methods_pass_thickness_and_cross_section(calisto_motorless):
    """Checks that the Rocket.add_*_fins method forward thickness and cross section to the fin sets."""
    rocket = calisto_motorless
    trapezoidal = rocket.add_trapezoidal_fins(
        n=4,
        root_chord=0.12,
        tip_chord=0.06,
        span=0.11,
        position=-1.04956,
        thickness=0.004,
        cross_section="rounded",
    )
    elliptical = rocket.add_elliptical_fins(
        n=4,
        root_chord=0.12,
        span=0.11,
        position=-1.04956,
        thickness=0.005,
        cross_section="airfoil",
    )
    free_form = rocket.add_free_form_fins(
        n=4,
        shape_points=[(0, 0), (0.08, 0.1), (0.12, 0)],
        position=-1.04956,
        thickness=0.006,
        cross_section="square",
    )

    assert trapezoidal.thickness == pytest.approx(0.004)
    assert trapezoidal.cross_section == "rounded"
    assert elliptical.thickness == pytest.approx(0.005)
    assert elliptical.cross_section == "airfoil"
    assert free_form.thickness == pytest.approx(0.006)
    assert free_form.cross_section == "square"
