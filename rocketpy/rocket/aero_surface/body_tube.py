import numpy as np

from rocketpy.mathutils.function import Function
from rocketpy.plots.aero_surface_plots import _BodyTubePlots
from rocketpy.prints.aero_surface_prints import _BodyTubePrints
from .aero_surface import AeroSurface

DEFAULT_ROUGHNESS = 60e-6  # In OpenRocket normal paint is 60e-6


class BodyTube(AeroSurface):
    """Class that defines a body tube.

    Note
    -----
    Local coordinate system:
        - Z axis along the longitudinal axis of symmetry, positive downwards (top -> bottom).
        - Origin located at the top of the body tube (the end closest to the
        rocket's nose).
    Attributes
    ----------
    BodyTube.length : int , float
        Length of the body tube, measured along the rocket's longitudal axis. Has units of meters.
    BodyTube.radius : int, float
        Outer radius of the body tube. Has units of meters.
    BodyTube.rocket_radius : int, float
        The reference rocket radius used for lift coefficient normalization.
        Has units of meters.
    BodyTube.roughness : int, float
        Average surface roughness height of the body tube. Has units of meters.
        Default is 60e-6, which corresponds to the "regular paint" finish in OpenRocket
    BodyTube.name : str
        Name of the body tube.
    BodyTube.wetted_area : float
        Area of the body tube's outer surface in contact with the airflow, equal to 2 * pi * radius * length.
        Has units of square meters.
    BodyTube.fineness_ratio : float
        Ratio between the body tube's length and its diameter. Dimensionless.
    BodyTube.cpx : int, float
        x local coordinate of the center of pressure of the body tube.
    BodyTube.cpy : int, float
        y local coordinate of the center of pressure of the body tube.
    BodyTube.cpz : int, float
        z local coordinate of the center of pressure of the body tube.
    BodyTube.cp : tuple
        Tuple containing the coordinates of the center of pressure of the body tube.
    BodyTube.clalpha : Function
        Lift coefficient slope as a function of Mach number. Always zero for a body tube.
    BodyTube.cl : Function
        Lift coefficient as a function of angle of attack and Mach number. Always zero for a body tube.

    """

    def __init__(self, length, radius, rocket_radius, roughness=None, name="Body Tube"):
        """Initializes the BodyTube class

        Parametrs
        ---------
        length : int, float
            Length of the body tube in meters.
        radius: int, float
            Outer radius of the body tube in meters.
        rocket_radius : int, float
            The reference rocket radius used for lift coefficient normalization, in meters.
        roughness : int, float, optional
            Average surface roughness height in meters. If None, 60e-6m ("regular paint" finish in OpenRocket).
        name : str, optional
            Name of the bidy tube. Default is "Body Tube".

        Returns
        -------
        None
        """
        super().__init__(name, np.pi * rocket_radius**2, 2 * rocket_radius)
        self._length = length
        self._radius = radius
        self._roughness = DEFAULT_ROUGHNESS if roughness is None else roughness
        self._rocket_radius = rocket_radius

        self.evaluate_geometrical_parameters()
        self.evaluate_lift_coefficient()
        self.evaluate_center_of_pressure()

        self.plots = _BodyTubePlots(self)
        self.prints = _BodyTubePrints(self)

    @property
    def length(self):
        return self._length

    @length.setter
    def length(self, value):
        self._length = value
        self.evaluate_geometrical_parameters()
        self.evaluate_center_of_pressure()

    @property
    def rocket_radius(self):
        return self._rocket_radius

    @rocket_radius.setter
    def rocket_radius(self, value):
        self._rocket_radius = value
        self.evaluate_lift_coefficient()

    @property
    def radius(self):
        return self._radius

    @radius.setter
    def radius(self, value):
        self._radius = value
        self.evaluate_geometrical_parameters()

    @property
    def roughness(self):
        return self._roughness

    @roughness.setter
    def roughness(self, value):
        self._roughness = value

    def evaluate_geometrical_parameters(self):
        self.wetted_area = 2 * np.pi * self.radius * self.length
        self.fineness_ratio = self.length / (2 * self.radius)

    def evaluate_lift_coefficient(self):
        self.clalpha = Function(
            lambda mach: 0,
            "Mach",
            f"Lift coefficient derivative for {self.name}",
        )
        self.cl = Function(
            lambda alpha, mach: self.clalpha(mach) * alpha,
            ["Alpha (rad)", "Mach"],
            "Cl",
        )

    def evaluate_center_of_pressure(self):
        self.cpx = 0
        self.cpy = 0
        self.cpz = self.length / 2
        self.cp = (self.cpx, self.cpy, self.cpz)

    def info(self):

        self.prints.geometry()
        self.prints.lift()

    def all_info(self):
        self.prints.all()
        self.plots.all()

    def to_dict(self, **kwargs):
        data = {
            "length": self._length,
            "radius": self._radius,
            "rocket_radius": self._rocket_radius,
            "roughness": self._roughness,
            "name": self.name,
        }
        if kwargs.get("include_outputs", False):
            clalpha = self.clalpha
            cl = self.cl
            if kwargs.get("discretize", False):
                clalpha = clalpha.set_discrete(0, 4, 50)
                cl = cl.set_discrete(
                    (-np.pi / 6, 0), (np.pi / 6, 2), (10, 10), mutate_self=False
                )

            data.update(
                {
                    "cp": self.cp,
                    "clalpha": clalpha,
                    "cl": cl,
                    "wetted_area": self.wetted_area,
                    "fineness_ratio": self.fineness_ratio,
                }
            )
        return data

    @classmethod
    def from_dict(cls, data):
        return cls(
            length=data["length"],
            radius=data["radius"],
            rocket_radius=data["rocket_radius"],
            roughness=data["roughness"],
            name=data["name"],
        )
