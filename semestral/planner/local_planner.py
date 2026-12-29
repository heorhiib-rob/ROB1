import numpy as np

from robotics_toolbox.core.se3 import SE3
from semestral.planner.global_planner import GlobalPlanner
from semestral.perception.motion_model import MotionModel
from semestral.planner.search.problem import SearchProblem

"""
TODO add command queue
"""

class LocalPlanner:
    def __init__(
            self,
            global_planner : GlobalPlanner,
            motion_model : MotionModel,
            max_speed : float = 0.015,
            horizon : float = 1.0,
            dt : float = 0.05
            ) -> None:

        self.global_planner = global_planner
        self.motion_model = motion_model
        
        if max_speed <= 0:
            raise ValueError("Speed must be positive")
        self.max_speed = max_speed

        if horizon <= 0:
            raise ValueError("Horizon must be positive")
        self.horizon = horizon

        if dt <= 0:
            raise ValueError("Time step must be positive")
        self.dt = dt

        self.n_steps = int(np.ceil(horizon / dt))

        self.search_problem: SearchProblem | None = None

    def set_search_problem(self, problem: SearchProblem) -> None:
        self.search_problem = problem

    def plan(
            self, 
            start_time : float,
            start_progress : float | None = None
        ) -> list[tuple[float, SE3]]:
        """
        Main local planing method

        returns:
        waypoints : list of waypoints in form (time, pose)
        """

        if self.search_problem is None:
            raise RuntimeError("Search problem is not initialized")

        waypoints = []

        s0 = start_progress if start_progress is not None else self.global_planner.progress
        length = self.global_planner.path.total_length

        if s0 < 0:
            raise ValueError("Progress must be non-negative")

        if s0 >= length:
            return []

        t_end = (length - s0) / self.max_speed
        t_limit = min(t_end, self.horizon)

        for step in range(self.n_steps + 1):
            t = min(step * self.dt, t_limit)
            if t > self.horizon + 1e-12:
                break

            curr_progress = min(s0 + self.max_speed * t, length)
            state = self.global_planner.get_state(curr_progress)

            target_pose = self.search_problem.get_pose(
                state,
                timestamp = start_time + t
            )

            waypoints.append((t, target_pose))

            if t >= t_limit:
                break

        return waypoints