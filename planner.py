import numpy as np
import matplotlib.pyplot as plt

from typing import Any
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


tr1 :list[Trajectory] = [
    Line.from_t(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.2])
        )
]

tr2 : list[Trajectory] = [
    Line.from_t(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.08])
        ),
    
    Line.from_t(
        np.array([0.0, 0.0, 0.08]),
        np.array([0.07, 0.0, 0.15])
        ),

    Line.from_t(
        np.array([0.07, 0.0, 0.15]),
        np.array([0.07, 0.0, 0.2])
        )
]

tr3 : list[Trajectory] = [
    Line.from_t(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.05])
        ),
    
    Line.from_t(
        np.array([0.0, 0.0, 0.05]),
        np.array([-0.05, 0.0, 0.1])
        ),

    Line.from_t(
        np.array([-0.05, 0.0, 0.1]),
        np.array([-0.05, 0.05, 0.15])
        ),

    Line.from_t(
        np.array([-0.05, 0.05, 0.15]),
        np.array([-0.05, 0.05, 0.2])
        )
    
]

tr4 : list[Trajectory] = [
    Line.from_t(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.03])
        ),

    Line.from_t(
        np.array([0.0, 0.0, 0.03]),
        np.array([-0.015, 0.0, 0.045])
        ),

    Line.from_t(
        np.array([-0.015, 0.0, 0.045]),
        np.array([-0.015, 0.0, 0.105])
        ),

    Arc(
        start_pt=SE3(np.array([-0.015, 0.0, 0.105])),
        center=np.array([0.035, 0, 0.105]),
        axis=np.array([0, 1, 0]),
        angle=np.pi/2
    ),

    Line.from_t(
        np.array([0.035, 0, 0.155]),
        np.array([0.085, 0, 0.155])
    )
]

dx = 0.03 * np.tan(np.pi / 6)

tr5 : list[Trajectory] = [
    Line.from_t(
        np.array([0, 0, 0]),
        np.array([0, 0, 0.03])
    ),

    Line.from_t(
        np.array([0, 0, 0.03]),
        np.array([-dx, 0, 0.06])
    ),

    Line.from_t(
        np.array([-dx, 0, 0.06]),
        np.array([-dx, -0.05, 0.11])
    ),

    Arc(
        start_pt=SE3(np.array([-dx, -0.05, 0.11])),
        center=np.array([-dx, 0, 0.11]),
        angle=np.pi/2,
        axis=np.array([-1, 0, 0])
    ),

    Line.from_t(
        np.array([-dx, 0, 0.16]),
        np.array([0.05 - dx, 0.05, 0.16])
    ),

    Line.from_t(
        np.array([0.05 - dx, 0.05, 0.16]),
        np.array([0.05 - dx, 0.1, 0.16])
    )
]

TRAJECTORIES : dict[str, list[Trajectory]] = {
    "A" : tr1,
    "B" : tr2,
    "C" : tr3,
    "D" : tr4,
    "E" : tr5
}

class Path :
    def __init__(self, segments : list[Trajectory]):

        if len(segments) == 0:
            raise ValueError("Path has contain at least 1 segment")

        self.path = list(segments)
        self.lengths = np.array([s.length() for s in self.path])

        if np.any(self.lengths <= 1e-9):
            raise ValueError("Path contains a zero-length segment")

        self.cumulative_lengths = np.concatenate(
            ([0.0], np.cumsum(self.lengths))
        )
        self.total_length = self.cumulative_lengths[-1]

        self._check_continuity()

    def _find_segment(self, s : float) -> tuple[int, float]:
        """
        Returns index of segment and ints local parametr

        params : 
        s : global distance from the maze start [m]

        returns :
        idx : index of current segment 
        t : local parametr
        """

        dist = np.clip(s, 0, self.total_length)
        idx = np.searchsorted(
            self.cumulative_lengths,
            dist,
            side="right"
        ) - 1

        idx = min(idx, len(self.path) - 1) 
        
        t = (dist - self.cumulative_lengths[idx]) / self.lengths[idx] 
        return int(idx), float(np.clip(t, 0.0, 1.0))

    def get_pose(self, s : float) -> SE3:
        """
        Returns pose at distance s along the path

        params : 
        s : distance from the path start [m]
        
        returns :
        pose : next pose of the path R^3
        """

        idx, t = self._find_segment(s)
        return self.path[idx].get_pose(t)

    def get_position(self, s : float) -> np.ndarray:
        idx, t = self._find_segment(s)
        return self.path[idx].get_position(t)

    def get_derivative(self, s : float) -> np.ndarray:
        """
        dp/ds = 1/L_i * dr/dt
        """
        idx, t = self._find_segment(s)
        v = self.path[idx].get_derivative(t)
        l = self.lengths[idx]

        return 1/l * v

    def get_second_derivative(self, s : float) -> np.ndarray:
        idx, t = self._find_segment(s)
        a = self.path[idx].get_second_derivative(t)
        l = self.lengths[idx]

        return 1/(l**2) * a

    def get_curvature(self, s : float) -> float:
        idx, t = self._find_segment(s)
        return self.path[idx].get_curvature(t)

    def get_tangent(self, s : float) -> np.ndarray:
        return self.get_derivative(s)

    def inverse(
            self, 
            flange_pose : SE3,
            s_min : float = 0.0,
            s_max : float | None = None
            ) -> float:
        p = flange_pose.translation

        if s_max is None :
            s_max = self.total_length

        s_min = max(0.0, s_min)
        s_max = min(self.total_length, s_max)

        if s_max is not None and s_max < s_min:
            return -1.0

        best_error = float("inf")
        best_s = None

        for idx, segment in enumerate(self.path):
            start = self.cumulative_lengths[idx]
            end = self.cumulative_lengths[idx + 1]

            lower = max(start, s_min)
            upper = min(end, s_max)

            if lower > upper:
                continue

            
            t_min = (lower - start) / self.lengths[idx]
            t_max = (upper - start) / self.lengths[idx] 

            t = segment.inverse(flange_pose)
            t = np.clip(t, t_min, t_max)

            position = segment.get_position(t)

            error = np.linalg.norm(position - p)    

            if error < best_error :
                best_error = error
                best_s = (self.cumulative_lengths[idx] + 
                    t * self.lengths[idx])

        if best_s is None:
            raise ValueError("No matching segment found")

        return float(best_s)

    def _check_continuity(self, tol: float = 1e-6) -> None:
        for first, second in zip(self.path, self.path[1:]):
            p_end = first.get_position(1.0)
            p_start = second.get_position(0.0)

            error = np.linalg.norm(p_end - p_start)

            if error > tol:
                raise ValueError("Discontinuous path") 
    
class Planner:
    """
    """

    def __init__(
            self,
            trajectory : list[Trajectory],
            base_to_maze_trans : SE3,
            step : float = 0.01
        ):
        if not trajectory:
            raise ValueError("Empty trajectory")

        rev_trajectory = [segment.reverse() for segment in reversed(trajectory)]
        self.trajectory = rev_trajectory + trajectory
        self.transform = base_to_maze_trans

        self.curr_idx = 0
        self.progress = 0.0

        self.step = step
        self.finished = False
        self.endpoint_tol = 0.0005

    @property
    def current_segment(self):
        return self.trajectory[self.curr_idx]

    # === Public ====
    def update_progress(self, flange_pose : SE3) -> None:
        """
        Updates inner variable 'progress' based on hoops pose
        """
        pose = self.transform * flange_pose
        t = self.current_segment.inverse(pose)

        self.progress = float(np.clip(t, 0.0, 1.0))

        end = self.current_segment.end

        distance = np.linalg.norm(
            pose.translation - end.translation
        )

        if distance <= self.endpoint_tol:

            if self.curr_idx == len(self.trajectory) - 1:
                self.progress = 1.0
                self.finished = True
            else:
                self.curr_idx += 1
                self.progress = 0.0

    def get_next_pose(self) -> SE3:
        """
        Returns a pose of TCP as a next step
        """

        if self.finished:
            return self.transform.inverse() * self.current_segment.end

        dt = self.step / self.current_segment.get_speed(
            self.progress
        )

        t = min(self.progress + dt, 1.0)

        return self.transform.inverse() * self.current_segment.get_pose(t) 

    def is_finished(self):
        return self.finished


def test_trajectory(tr: list[Trajectory]):
    for segment in tr:
        for t in np.linspace(0, 1, 11):
            pose = segment.get_pose(t)
            t_inv = segment.inverse(pose)

            if not np.isclose(t, t_inv):
                return "FAIL"


    return "OK"

def plot_trajectory(trajectory: list[Trajectory], n: int = 100):
    fig = plt.figure(figsize=(12, 10))

    ax3d = fig.add_subplot(221, projection='3d')
    ax_xy = fig.add_subplot(222)
    ax_xz = fig.add_subplot(223)
    ax_yz = fig.add_subplot(224)
    ax_yz.invert_xaxis()
    for i, segment in enumerate(trajectory):
        points = np.array([
            segment.get_pose(t).translation
            for t in np.linspace(0, 1, n)
        ])

        x, y, z = points.T

        label = f"{type(segment).__name__} {i}"

        ax3d.plot(x, y, z, label=label)
        ax_xy.plot(x, y)
        ax_xz.plot(x, z)
        ax_yz.plot(y, z)

    ax3d.set_title("3D trajectory")
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
    ax3d.set_aspect("equal")
    ax3d.legend()

    ax3d.set_proj_type("ortho")
    ax3d.view_init(elev=35.264, azim=-135)

    ax3d.set_xlim(-0.1, 0.1)
    ax3d.set_ylim(-0.1, 0.1)
    ax3d.set_zlim(0.0, 0.2)

    ax3d.set_box_aspect([1, 1, 1])

    for ax, a, b in [
        (ax_xy, "X", "Y"),
        (ax_xz, "X", "Z"),
        (ax_yz, "Y", "Z")
    ]:
        ax.set_title(a + b)
        ax.set_xlabel(a)
        ax.set_ylabel(b)
        ax.set_aspect("equal")
        ax.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_trajectory(TRAJECTORIES["C"])