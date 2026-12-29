import numpy as np
import pytest 

from rocketpy.rocket.drag.pressure_drag import(
    stagnation_pressure_coefficient,
    rounded_leading_edge_coefficient,
    fin_leading_edge_drag,
)

REFERENCE_AREA = np.pi * 0.0635**2
SPAN, THICKNESS, N_FINS = 0.11, 0.003, 4

@pytest.mark.parametrize(
    "mach, expected",
    [
        (0.0, 0.85),
        (0.5, 0.85 * (1 + 0.5**2 / 4 + 0.5**4 / 40)),
        (2.0, 0.85 * (1.84 - 0.76 / 4 + 0.166 / 16 + 0.035 / 64)),
    ],
)

def test_stagnation_pressure_coefficient(mach, expected):
    """Checks the subsonic and supersonic stagnation pressure forumlas."""
    assert stagnation_pressure_coefficient(mach) == pytest.approx(expected)

def test_stagnation_pressure_coefficient_near_mach_one():
    """Both formulas give nearly the same value at Mach 1. OpenRocket's 
    formulas have a small jump of about 0.005 there."""
    below = stagnation_pressure_coefficient(1.0)
    above = stagnation_pressure_coefficient(1.0 + 1e-9)
    assert below == pytest.approx(above, abs=1e-2)



def test_rounded_leading_edge_coefficient_at_rest():
    """A rounded leading edge has no pressure drag at Mach 0."""
    assert rounded_leading_edge_coefficient(0.0) == pytest.approx(0.0)

@pytest.mark.parametrize("mach", [0.9, 1.0])
def test_rounded_leading_edge_coefficient_is_continuous(mach):
    """The three Mach number ranges join almost without jumps (OpenRocket's
    formulas differ by about 0.1 % at Mach 0.9)."""
    below = rounded_leading_edge_coefficient(mach - 1e-9)
    above = rounded_leading_edge_coefficient(mach)
    assert below == pytest.approx(above, rel=2e-3)


def test_fin_leading_edge_drag_square():
    """A square leading edge perpendicular to the flow has stagnation
    pressure on its whole frontal area."""
    stagnation_cd = stagnation_pressure_coefficient(0.5)
    result = fin_leading_edge_drag(
        0.5, stagnation_cd, "square", 0.0, SPAN, THICKNESS, N_FINS, REFERENCE_AREA
    )
    expected = stagnation_cd * SPAN * THICKNESS * N_FINS / REFERENCE_AREA
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("mach", [0.3, 0.95, 1.5])
def test_fin_leading_edge_drag_rounded_equals_airfoil(mach):
    """Rounded and airfoil cross sections share the same leading edge."""
    stagnation_cd = stagnation_pressure_coefficient(mach)
    rounded = fin_leading_edge_drag(
        mach, stagnation_cd, "rounded", 0.0, SPAN, THICKNESS, N_FINS, REFERENCE_AREA
    )
    airfoil = fin_leading_edge_drag(
        mach, stagnation_cd, "airfoil", 0.0, SPAN, THICKNESS, N_FINS, REFERENCE_AREA
    )
    assert rounded == pytest.approx(airfoil)


def test_fin_leading_edge_drag_swept_edge():
    """A leading edge swept by 60 degrees has a quarter of the drag, since
    cos(60 deg)**2 = 0.25."""
    stagnation_cd = stagnation_pressure_coefficient(0.5)
    straight = fin_leading_edge_drag(
        0.5, stagnation_cd, "square", 0.0, SPAN, THICKNESS, N_FINS, REFERENCE_AREA
    )
    swept = fin_leading_edge_drag(
        0.5,
        stagnation_cd,
        "square",
        np.radians(60),
        SPAN,
        THICKNESS,
        N_FINS,
        REFERENCE_AREA,
    )
    assert swept == pytest.approx(straight / 4)


def test_fin_leading_edge_drag_unknown_cross_section():
    """An unknown cross section raises a ValueError."""
    with pytest.raises(ValueError):
        fin_leading_edge_drag(
            0.5, 1.0, "triangle", 0.0, SPAN, THICKNESS, N_FINS, REFERENCE_AREA
        )
