import numpy as np
import pytest 

from rocketpy.rocket.drag.base_drag import(
    base_drag_coefficient, 
    body_base_area, 
    body_base_drag,
    fin_base_drag,
)

REFERENCE_AREA = np.pi * 0.0635**2

@pytest.mark.parametrize(
    "mach, expected",
    [
        (0.0, 0.12),
        (0.5, 0.12 + 0.13 * 0.5**2),
        (1.0, 0.25),
        (2.0, 0.125),
    ],
)

def test_base_drag_coefficient(mach, expected):
    """Checks the subsonic and supersonic base drag formulas."""
    assert base_drag_coefficient(mach) == pytest.approx(expected)




def test_base_drag_coefficient_is_continuous_at_mach_one():
    """Both formulas give the same value at Mach 1."""
    below = base_drag_coefficient(1.0 - 1e-9)
    above = base_drag_coefficient(1.0 + 1e-9)
    assert below == pytest.approx(above, rel=1e-6)


def test_body_base_area_last_component():
    """The last component its whole aft end."""
    assert body_base_area(0.1, 0.0) == pytest.approx(np.pi * 0.1**2)


@pytest.mark.parametrize("next_fore_radius", [0.1, 0.2])
def test_body_base_area_covered_by_next_component(next_fore_radius):
    """A component followed by one as wide or wider has no base."""
    assert body_base_area(0.1, next_fore_radius) == 0.0


def test_body_base_area_step():
    """A step down in radius exposes only the ring between both radii."""
    expected = np.pi * (0.1**2 - 0.06**2)
    assert body_base_area(0.1, 0.06) == pytest.approx(expected)


def test_body_base_drag_without_nozzle():
    """Base drag scales with the ratio of base area to reference area."""
    result = body_base_drag(0.2, REFERENCE_AREA, REFERENCE_AREA)
    assert result == pytest.approx(0.2)


def test_body_base_drag_removes_nozzle_area():
    """The nozzle exit area is removed from the base area."""
    nozzle = REFERENCE_AREA / 4
    result = body_base_drag(0.2, REFERENCE_AREA, REFERENCE_AREA, nozzle)
    assert result == pytest.approx(0.2 * 0.75)


def test_body_base_drag_nozzle_larger_than_base():
    """A nozzle larger than the base cannot make the base drag negative."""
    result = body_base_drag(0.2, REFERENCE_AREA, REFERENCE_AREA, 2 * REFERENCE_AREA)
    assert result == 0.0


@pytest.mark.parametrize(
    "cross_section, factor",
    [("square", 1.0), ("rounded", 0.5), ("airfoil", 0.0)],
)
def test_fin_base_drag_cross_sections(cross_section, factor):
    """Square trailing edges give full base drag, rounded half and airfoil
    none."""
    result = fin_base_drag(0.2, cross_section, 0.11, 0.003, 4, REFERENCE_AREA)
    expected = 0.2 * factor * 0.11 * 0.003 * 4 / REFERENCE_AREA
    assert result == pytest.approx(expected)


def test_fin_base_drag_unknown_cross_section():
    """An unknown cross section raises a KeyError."""
    with pytest.raises(KeyError):
        fin_base_drag(0.2, "triangle", 0.11, 0.003, 4, REFERENCE_AREA)
