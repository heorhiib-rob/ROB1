import numpy as np

from src.robotics_toolbox.core.se3 import SE3
from semestral.planner.global_planner import GlobalPlanner
from semestral.perception.motion_model import MotionModel

class LocalPlanner:
    def __init__(
            self,
            global_planner : GlobalPlanner,
            motion_model : MotionModel,
            max_speed : float = 0.02,
            horizon : float = 1.0,
            dt : float = 0.1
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

        curr_progress = self.global_planner.progress
        waypoints = []

        for step in range(self.n_steps + 1):
            if step * self.dt > self.horizon:
                break

            if curr_progress >= self.global_planner.path.total_length:
                break

            curr_pose = self.global_planner.path.get_pose(curr_progress)

            timestamp = start_time + step * self.dt
            maze_pose = self.motion_model.predict(timestamp)

            target_pose = maze_pose * curr_pose

            waypoints.append((step * self.dt, target_pose))
            curr_progress += self.max_speed * self.dt
            curr_progress = min(curr_progress, self.global_planner.path.total_length)

        return waypoints