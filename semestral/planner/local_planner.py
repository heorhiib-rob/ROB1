import numpy as np

from robotics_toolbox.core.se3 import SE3
from semestral.planner.global_planner import GlobalPlanner
from semestral.perception.motion_model import MotionModel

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

    def plan(self, start_time : float) -> list[tuple[float, SE3]]:
        """
        Main local planing method

        returns:
        waypoints : list of waypoints in form (time, pose)
        """

        waypoints = []

        s0 = self.global_planner.progress
        length = self.global_planner.path.total_length

        if s0 >= length:
            return []

        t_end = (length - s0) / self.max_speed

        for step in range(self.n_steps + 1):
            t = min(step * self.dt, t_end)
            if t > self.horizon + 1e-12:
                break

            curr_progress = min(s0 + self.max_speed * t, length)
            curr_pose = self.global_planner.path.get_pose(curr_progress)

            maze_pose = self.motion_model.predict(start_time + t)

            target_pose = maze_pose * curr_pose

            waypoints.append((t, target_pose))

            if t >= t_end:
                break

        return waypoints