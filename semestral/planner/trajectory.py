import numpy as np

from robotics_toolbox.core.se3 import SE3 
from robotics_toolbox.core.so3 import SO3
from abc import ABC, abstractmethod
from copy import copy

class Trajectory(ABC):

    _reversed = False

    @abstractmethod
    def length(self) -> float:
        pass

    @abstractmethod
    def _get_derivative(self, t : float) -> np.ndarray:
        pass

    @abstractmethod
    def _get_position(self, t : float) -> np.ndarray:
        pass

    @abstractmethod
    def _inverse(self, flange_pose : SE3) -> float:
        pass

    @abstractmethod
    def _get_second_derivative(self, t : float) -> np.ndarray:
        pass

    def get_second_derivative(self, t : float) -> np.ndarray:
        return self._get_second_derivative(self._map_t(t))

    def get_derivative(self, t : float) -> np.ndarray:
        v = self._get_derivative(self._map_t(t))
        return -v if self._reversed else v
    
    def inverse(self, flange_pose: SE3) -> float:
        t = self._inverse(flange_pose)
        return self._map_t(t)

    def get_speed(self, t : float) -> float:
        par = self._map_t(t)
        return np.linalg.norm(self._get_derivative(par))

    def get_tangent(self, t : float) -> np.ndarray:
        v = self.get_derivative(t) # tangent
        return v/np.linalg.norm(v) 

    def get_pose(self, t: float) -> SE3:
        par = self._map_t(t)
        return SE3(
            self._get_position(par),
            self._get_rotation(t)
        )

    def get_position(self, t : float) -> np.ndarray:
        return self._get_position(self._map_t(t))

    def get_curvature(self, t : float):
        v = self.get_derivative(t)
        a = self.get_second_derivative(t)

        num = np.linalg.norm(np.cross(v, a))
        speed = np.linalg.norm(v)

        if np.isclose(speed, 0):
            raise ValueError("Curvature not defined")

        return num/speed**3

    def _get_rotation(self, t : float) -> SO3:
        z = self.get_tangent(t)

        up = np.array([0, 0, 1.0])
        if abs(z @ up) > 0.99: # parallel
            up = np.array([0, 1.0, 0])

        x = np.cross(up, z)
        x = x / np.linalg.norm(x)

        y = np.cross(z, x)

        return SO3(np.column_stack((x,y,z)))

    def reverse(self):
        res = copy(self)
        res._reversed = not self._reversed
        return res

    def _map_t(self, t : float) -> float:
        return 1.0 - t if self._reversed else t

    @property
    def end(self):
        return self.get_pose(1.0)

class Arc(Trajectory):
    """
    f(t) = [

    ]
    """
    def __init__(
            self, 
            start_pt : SE3,
            center : np.ndarray,
            axis : np.ndarray,
            angle : float
            ):
        self.start_pt = start_pt.translation
        self.center = center
        self.axis = axis / np.linalg.norm(axis)
        self.angle = angle

        self.radial = self.start_pt - self.center
        self.radius = np.linalg.norm(self.radial)

    def _get_position(self, t):
        R = SO3.exp(self.axis * self.angle * t)

        return self.center + R.act(self.radial)

    def _get_derivative(self, t: float) -> np.ndarray:
        radial = self._get_position(t) - self.center

        return self.angle * np.cross(self.axis, radial)

    def _get_second_derivative(self, t: float) -> np.ndarray:
        return self.angle * np.cross(self.axis, self._get_derivative(t))

    def length(self) -> float:
        return float(self.radius * abs(self.angle))

    def _inverse(self, flange_pose: SE3) -> float:
        u = flange_pose.translation - self.center

        alpha = np.arctan2(
            self.axis @ np.cross(self.radial, u),
            self.radial @ u
        )

        return float(alpha / self.angle)

class Line(Trajectory):
    """
    A trajectory line segment primitive
    """
    def __init__(self, start_pt : SE3, end_pt : SE3):
        self.start_pt = start_pt.translation
        self.end_pt = end_pt.translation

        self.direction = self.end_pt - self.start_pt

    @classmethod
    def from_t(cls, start_t : np.ndarray, end_t : np.ndarray):
        return cls(SE3(start_t), SE3(end_t))

    def _get_position(self, t):
        return self.start_pt + t * self.direction

    def _get_derivative(self, t) -> np.ndarray:
        return self.direction

    def _get_second_derivative(self, t: float) -> np.ndarray:
        return np.zeros(3)

    def _inverse(self, flange_pose : SE3) -> float:
        p = flange_pose.translation
        v = self.direction

        return float(((p - self.start_pt) @ v) / (v @ v))

    def length(self):
        return np.linalg.norm(self.end_pt - self.start_pt)
