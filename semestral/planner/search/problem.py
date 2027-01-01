from semestral.planner.search.space import SearchSpace
from semestral.planner.search.state import SearchState
from semestral.control.robot import Robot
from semestral.perception.motion_model import MotionModel

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3

import numpy as np

class SearchProblem:
    def __init__(
            self,
            space : SearchSpace,
            robot : Robot,
            motion_model : MotionModel,
            start_time : float,
    ) -> None:
        self.space = space
        self.robot = robot
        self.motion_model = motion_model
        self.start_time = start_time


    def get_pose(
            self, 
            state: SearchState,
            timestamp : float | None = None
        ) -> SE3:
        pose = self.space.get_pose(state)

        t = self.start_time if timestamp is None else timestamp

        return self.transform_pose(pose, state.phi, t)
    
    def get_candidates(
            self,
            state : SearchState
    ) -> list[np.ndarray]:
        if not self.space.in_bounds(state):
            return []

        pose = self.get_pose(state)
        return self.robot.get_ik_candidates(pose)

    def connect(
            self,
            start   : SearchState,
            end     : SearchState,
            q_start : np.ndarray,
            resolution : float = 0.002,
            max_joint_step : float = 0.1
    ) -> list[np.ndarray] | None:
        if end.s <= start.s:
            return None
        if not self.space.in_bounds(start):
            return None
        if not self.space.in_bounds(end):
            return None
        if not np.isfinite(resolution) or resolution <= 0.0:
            return None
        if not np.isfinite(max_joint_step) or max_joint_step <= 0.0:
            return None
        
        #* Number of steps
        dist = self.space.distance(start, end)
        n_steps = max(1, int(np.ceil(dist / resolution)))

        trajectory = [q_start]
        q_prev = q_start
        for i in range(1, n_steps + 1):
            alpha = i / n_steps

            state = self.space.interpolate(start, end, alpha)
            candidates = self.get_candidates(state)
            if len(candidates) == 0:
                return None

            best_error = float("inf")
            best_cfg = None
            for cfg in candidates:
                dq = np.max(np.abs(cfg - q_prev))
                if dq > max_joint_step:
                    continue

                error = np.linalg.norm(cfg - q_prev)
                if error < best_error:
                    best_error = error
                    best_cfg = cfg

            if best_cfg is None:
                return None

            trajectory.append(best_cfg)
            q_prev = best_cfg

        return trajectory

    def validate_configuration(
            self,
            state : SearchState,
            q : np.ndarray,
            max_pose_error : float = 1e-3,
            max_deg_error  : float = 1.0
    ) -> bool:
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            return False
        if not self.space.in_bounds(state):
            return False
        if not self.robot.in_limits(q):
            return False

        hoop_pose = self.robot.get_hoop_pose(q)
        desired_pose = self.get_pose(state)

        pos_error = np.linalg.norm(
            hoop_pose.translation - desired_pose.translation
        )

        R_err = desired_pose.rotation.rot.T @ hoop_pose.rotation.rot
        rot_error = np.arccos(
            np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
        )

        if not np.isfinite(pos_error) or not np.isfinite(rot_error):
            return False

        if pos_error > max_pose_error or rot_error > np.deg2rad(max_deg_error):
            return False

        return True

    def find_start(
        self,
        q_ref: np.ndarray
    ) -> tuple[SearchState, np.ndarray] | None:

        for deg in range(181):
            angle = np.deg2rad(deg)

            if deg == 0:
                phis = [0.0]
            elif deg == 180:
                phis = [-np.pi]
            else:
                phis = [-angle, angle]

            candidates = []

            for phi in phis:
                state = SearchState(0.0, phi)

                for cfg in self.get_candidates(state):
                    if self.validate_configuration(state, cfg):
                        candidates.append((state, cfg))

            candidates.sort(
                key=lambda item: np.linalg.norm(item[1] - q_ref)
            )

            for state, cfg in candidates:
                target = SearchState(
                    s=min(0.04, self.space.path.total_length),
                    phi=state.phi,
                    u=state.u,
                    v=state.v
                )

                if self.connect(state, target, cfg) is not None:
                    return state, cfg

        return None

    def transform_pose(
        self,
        pose: SE3,
        phi: float,
        timestamp: float
    ) -> SE3:

        maze_pose = self.motion_model.predict(timestamp)
        hoop_pose = maze_pose * pose

        preferred_pose = self.robot.orient_hoop(hoop_pose)

        return SE3(
            translation=preferred_pose.translation,
            rotation=preferred_pose.rotation * SO3.rz(phi)
        )
