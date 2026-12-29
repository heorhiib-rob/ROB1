from semestral.planner.path import Path
from semestral.planner.search.state import SearchState

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3

import numpy as np

class SearchSpace:
    def __init__(
            self,
            path : Path,
            clearance : float,
            rotation_scale : float = 0.135
        ) -> None:
        self.path = path


        if not np.isfinite(clearance) or clearance < 0:
            raise ValueError("Clearance must be finite and non-negative")
        self.clearance = clearance

        if not np.isfinite(rotation_scale) or rotation_scale < 0:
            raise ValueError("Rotation scale must be finite and non-negative")
        self.rotation_scale = rotation_scale

    def in_bounds(self, state : SearchState) -> bool:
        if not np.all(np.isfinite([
            state.s, state.phi, state.u, state.v
        ])):
            return False

        length = self.path.total_length
        if state.s > length or state.s < 0:
            return False
        if abs(state.phi) > np.pi:
            return False

        if state.u**2 + state.v**2 > self.clearance**2:
            return False

        return True

    def get_pose(self, state : SearchState) -> SE3:
        if not self.in_bounds(state):
            raise ValueError("State is outside the search space")
        
        pose = self.path.get_pose(state.s)

        p = pose.translation
        R = pose.rotation
        x, y, _ = R.rot.T

        p_new = p + x * state.u + y * state.v
        R_new = R * SO3.rz(state.phi)

        return SE3(
            translation=p_new,
            rotation=R_new
        )

    def sample(self) -> SearchState:
        s = np.random.uniform(0.0, self.path.total_length)
        phi = np.random.uniform(-np.pi/4, np.pi/4)

        # inside clearance circle
        theta = np.random.uniform(0.0, 2*np.pi)
        r = self.clearance * np.sqrt(np.random.uniform(0.0, 1.0))

        # transform
        u = r * np.cos(theta)
        v = r * np.sin(theta)

        return SearchState(
            s = s,
            phi = phi,
            u = u,
            v = v
        )

    def distance(
            self, 
            a : SearchState,
            b : SearchState
    ) -> float:
        ds = b.s - a.s
        du = b.u - a.u
        dv = b.v - a.v

        dphi = b.phi - a.phi
        dphi = np.arctan2(np.sin(dphi), np.cos(dphi))

        return float(np.sqrt(
            ds**2 +
            du**2 +
            dv**2 +
            (self.rotation_scale * dphi) ** 2
        ))

    def interpolate(
            self,
            a : SearchState,
            b : SearchState,
            t : float
    ) -> SearchState:
        if not np.isfinite(t) or not 0.0 <= t <= 1.0:
            raise ValueError("Interpolation parameter must be in [0, 1]")

        s = a.s + t*(b.s - a.s)
        u = a.u + t*(b.u - a.u)
        v = a.v + t*(b.v - a.v)

        dphi = b.phi - a.phi
        dphi = np.arctan2(np.sin(dphi), np.cos(dphi))
        phi = a.phi + t*dphi
        phi = (phi + np.pi) % (2*np.pi) - np.pi

        return SearchState(
            s = s,
            u = u,
            v = v,
            phi = phi
        )
    