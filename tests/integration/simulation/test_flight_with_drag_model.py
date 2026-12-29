from rocketpy import Flight
from tests.unit.rocket.drag.test_openrocket_drag import build_reference_rocket


def test_flight_with_openrocket_drag_model(cesaroni_m1670, example_plain_env):
    """A full flight runs with the geometry-based drag model and gives a
    plausible drag coefficient."""
    rocket = build_reference_rocket()
    rocket.add_motor(cesaroni_m1670, position=0)
    drag_model = rocket.set_drag_model()

    flight = Flight(
        rocket=rocket,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=90,
        heading=0,
        terminate_on_apogee=True,
    )

    assert flight.apogee - example_plain_env.elevation > 0
    # Friction and base drag of a subsonic rocket: roughly 0.3 to 0.7
    max_speed_reynolds = 1e6
    drag = drag_model(0, 0, flight.max_mach_number, max_speed_reynolds, 0, 0, 0)
    assert 0.3 < drag < 0.7