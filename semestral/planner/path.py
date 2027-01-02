import numpy as np

from semestral.planner.trajectory import Trajectory
from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3

class Path :
    def __init__(self, segments : list[Trajectory], round_trip : bool = False):

        if len(segments) == 0:
            raise ValueError("Path has contain at least 1 segment")

        self.round_trip = round_trip

        self.path = list(segments)
        self.lengths = np.array([s.length() for s in self.path])

        if np.any(self.lengths <= 1e-9):
            raise ValueError("Path contains a zero-length segment")

        self.cumulative_lengths = np.concatenate(
            ([0.0], np.cumsum(self.lengths))
        )
        self.total_length = self.cumulative_lengths[-1]

        self.turnaround_s = (
            self.total_length / 2 
            if round_trip
            else None
        )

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


    def get_normal(
        self,
        s : float,
        eps : float = 0.015
    ) -> np.ndarray:
        s_max = self.total_length

        if self.turnaround_s is not None:
            s_max = self.turnaround_s

            if s > s_max:
                s = 2 * s_max - s
            
        p_before = self.get_position(max(0.0, s - eps))
        p_after = self.get_position(min(s_max, s + eps))

        normal = p_after - p_before
        norm = np.linalg.norm(normal)

        if norm < 1e-9:
            raise ValueError("Invalid normal orientation")

        return normal / norm

    def get_pose(self, s : float) -> SE3:
        """
        Returns pose at distance s along the path

        params : 
        s : distance from the path start [m]
        
        returns :
        pose : next pose of the path R^3
        """

        position = self.get_position(s)
        normal = self.get_normal(s)

        z = normal
        up = np.array([0.0, 1.0, 0.0])

        if abs(np.dot(up, z)) > 0.99:
            up = np.array([0.0, 0.0, 1.0])
        
        x = np.cross(up, z)
        x /= np.linalg.norm(x)

        y = np.cross(z, x)

        R = np.column_stack([x, y, z])

        res = SE3(
            translation=position,
            rotation = SO3(R)
        )

        return res

    def get_smooth_tangent(self, s : float, eps : float) -> np.ndarray:
        p_before = self.get_position(s-eps)
        p_after = self.get_position(s+eps)

        v = p_after - p_before
        norm = np.linalg.norm(v)
        if norm < 1e-6:
            norm = 1

        return v / norm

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
            raise ValueError("Invalid search interval")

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
 