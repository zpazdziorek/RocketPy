"""Drag coefficient of a rocket computed from its geometry, following the OpenRocket 26.11 Barrowman drag model."""

import numpy as np 

from rocketpy.mathutils.function import Function
from rocketpy.rocket.aero_surface import BodyTube, NoseCone, Tail
from rocketpy.rocket.aero_surface.fins.elliptical_fins import EllipticalFins
from rocketpy.rocket.aero_surface.fins.fin import Fin
from rocketpy.rocket.aero_surface.fins.fins import Fins
from rocketpy.rocket.aero_surface.fins.trapezoidal_fin import TrapezoidalFin
from rocketpy.rocket.aero_surface.fins.trapezoidal_fins import TrapezoidalFins

from .skin_friction import(
    body_friction_correction,
    body_friction_drag,
    fin_friction_drag,
    friction_coefficient,
    nose_cone_wetted_area,
    trapezoidal_mean_aerodynamic_chord,
)

class OpenRocketDrag:
    """Computes the drag coefficient of a rocket from the geometry of its
    aerodynamic surfaces, using the OpenRocket 26.11 Barrowman drag model.

    Currently only skin friction drag is implemented.

    Note
    ----
    The geometry is read from the rocket when the object is created. If the
    rocket's surfaces change afterwards, call ``update_geometry``.

    Attributes
    ----------
    OpenRocketDrag.rocket : rocketpy.Rocket
        Rocket whose drag is computed.
    OpenRocketDrag.reference_area : float
        Rocket reference area, in square meters.
    OpenRocketDrag.length : float
        Aerodynamic length of the rocket, from the nose cone tip to the aft
        end of the last body component, in meters.
    OpenRocketDrag.max_radius : float
        Largest radius of the body components, in meters.
    OpenRocketDrag.body_components : list
        Body components (nose cones, body tubes and tails) with their wetted
        areas and roughness, as tuples (component, wetted_area, roughness).
    OpenRocketDrag.fin_sets : list
        Fin sets and individual fins, as tuples (fins, n, fin_area,
        mean_aerodynamic_chord).
    """

    def __init__(self, rocket):
        """Initialize the drag model and read the rocket geometry.

        Parameters
        ----------
        rocket : rocketpy.Rocket
            Rocket whose drag is computed. Its aerodynamic surfaces must
            already be added.
        """
        self.rocket = rocket
        self.update_geometry()

    def update_geometry(self):
        """Read the geometry of the rocket's aerodynamic surfaces.

        Raises
        ------
        ValueError
            If the rocket has no body components.
        NotImplementedError
            If the rocket has a fin set whose mean aerodynamic chord cannot
            be computed yet.
        """
        self.reference_area = np.pi * self.rocket.radius**2
        self.body_components = []
        self.fin_sets = []
        axial_ends = []
        radii = []

        for component, position in self.rocket.aerodynamic_surfaces:
            if isinstance(component, (NoseCone, BodyTube, Tail)):
                top = position.z
                bottom = position.z - self.rocket._csys * component.length
                axial_ends.extend([top, bottom])
                radii.append(self._max_radius(component))
                self.body_components.append(
                    (
                    component,
                    self._wetted_area(component),
                    component.roughness,
                    )
                )
            elif isinstance(component, (Fins, Fin)):
                n = component.n if isinstance(component, Fins) else 1
                self.fin_sets.append(
                    (
                        component,
                        n,
                        component.Af,
                        self._mean_aerodynamic_chord(component)
                    )
                )
            
        if not self.body_components:
            raise ValueError(
                "The rocket needs at least one nose cone, body tube or tail"
                "to compute its drag."
            ) 

        self.length = max(axial_ends) - min(axial_ends)
        self.max_radius = max(radii)

    @staticmethod
    def _max_radius(component):
        """Largest radius of a body component, in meters."""
        if isinstance(component, NoseCone):
            return component.base_radius
        if isinstance(component, BodyTube):
            return component.radius
        return max(component.top_radius, component.bottom_radius)

    @staticmethod
    def _wetted_area(component):
        """Wetted area of a body component, in square meters."""
        if isinstance(component, NoseCone):
            return nose_cone_wetted_area(component)
        if isinstance(component, BodyTube):
            return component.wetted_area

        r1, r2 = component.top_radius, component.bottom_radius
        slant = np.sqrt((r1 - r2) ** 2 + component.length**2)
        return np.pi * (r1 + r2) * slant 

    @staticmethod
    def _mean_aerodynamic_chord(fins):
        """Mean aerodynamic chord of a fin set, in meters."""
        if isinstance(fins, (TrapezoidalFins, TrapezoidalFin)):
            return trapezoidal_mean_aerodynamic_chord(fins.root_chord, fins.tip_chord)
        if isinstance(fins, EllipticalFins):
            return 8 * fins.root_chord / (3 * np.pi)
        raise NotImplementedError(
            f"Drag of {type(fins).__name__} is not supported yet."
        )

    def length_reynolds(self, diameter_reynolds):
        """Convert a Reynolds number based on the rocket diameter, as computed
        by ``Flight``, into one based on the rocket length, as used by
        OpenRocket.

        Parameters
        ----------
        diameter_reynolds : float
            Reynolds number based on the rocket diameter.

        Returns
        -------
        float
            Reynolds number based on the rocket aerodynamic length.
        """
        return diameter_reynolds * self.length / (2 * self.rocket.radius)

    def friction_drag(self, mach, reynolds):
        """Skin friction drag coefficient of the whole rocket.

        Parameters
        ----------
        mach : float
            Free stream Mach number.
        reynolds : float
            Reynolds number based on the rocket aerodynamic length.

        Returns
        -------
        float
            Skin friction drag coefficient.
        """
        body = body_friction_drag(
            cf_values=[
                friction_coefficient(mach, reynolds, roughness, self.length)
                for _, _, roughness in self.body_components
            ],
            wetted_areas=[area for _, area, _ in self.body_components],
            reference_area=self.reference_area,
            correction=body_friction_correction(self.length, self.max_radius)
        )
        fins = sum(
            fin_friction_drag(
                cf=friction_coefficient(
                    mach, reynolds, component.roughness, self.length
                ),
                thickness=component.thickness,
                mean_aerodynamic_chord=mac,
                fin_area=fin_area,
                n=n,
                reference_area=self.reference_area,
            )
            for component , n, fin_area, mac in self.fin_sets
        )
        return body + fins 

    def __call__(self, alpha, beta, mach, reynolds, pitch_rate, yaw_rate, roll_rate):
       """Drag coefficient with the 7-argmuent signature used by ``Rocket.power_off_drag_7d`` and ``Rocket.power_on_drag_7d``.
       
       Parameters
        ----------
        alpha, beta : float
            Angles of attack and sideslip, in radians. Not used yet.
        mach : float
            Free stream Mach number.
        reynolds : float
            Reynolds number based on the rocket diameter, as computed by
            ``Flight``.
        pitch_rate, yaw_rate, roll_rate : float
            Angular rates, in rad/s. Not used.

        Returns
        -------
        float
            Drag coefficient.
       """
       return self.friction_drag(mach, self.length_reynolds(reynolds))

    def to_function(self):
        """Return the drag coefficient as a 7-input ``Function``.
        
        Returns 
        -------
        Function 
            Drag coefficient as a function of alpha, beta, mach, reynolds, pitch_rate, ywa_rate and roll_rate.
        """
        return Function(
            self,
            [
                "alpha",
                "beta",
                "mach",
                "reynolds",
                "pitch_rate",
                "yaw_rate",
                "roll_rate",
            ],
            ["Drag Coefficient"],
        )