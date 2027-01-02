import numpy as np
from enum import Enum
from dataclasses import dataclass

from semestral.control.robot_motion_model import RobotMotionModel
from semestral.planner.search.state import SearchState
from semestral.planner.search.problem import SearchProblem
from collections.abc import Callable

@dataclass
class TrajectoryPoint:
    state : SearchState
    q : np.ndarray
    timestamp : float
    
type Trajectory = list[TrajectoryPoint]

class CompressorAlgorithm(Enum):
    GREEDY = "greedy"
    RDP = "rdp"

class TrajectoryCompressor:
    def __init__(
        self,
        robot_motion_model : RobotMotionModel,
        position_tolerance : float,
        search_problem : SearchProblem,
        algorithm : CompressorAlgorithm = CompressorAlgorithm.GREEDY
    ) -> None:
        self.robot_motion_model = robot_motion_model
        self.position_tolerance = position_tolerance
        self.algorithm = algorithm
        self.problem = search_problem

        self.sample_dt = 0.05

    def compress(
        self,
        trajectory : Trajectory,
        start_time : float
    ) -> Trajectory:
        match self.algorithm:
            case CompressorAlgorithm.GREEDY:
                return self._compress_greedy(trajectory, start_time)
            
            case CompressorAlgorithm.RDP:
                return self._compress_rdp(trajectory, start_time)
            
            case _:
                raise RuntimeError("Unknown compression algorithm")
    

    def _compress_greedy(
        self,
        trajectory : Trajectory,
        start_time : float
    ) -> Trajectory:
        """
        Greedy trajectory compression algorithm

        Skip next points while the trajectory
        is within the tolerance
        """

        n = len(trajectory)
        if n <= 1: # 1 point trajectory is already compressed
            return trajectory.copy()
        
        compressed = [trajectory[0]] # start point is always start point

        start = 0
        current_time = start_time

        while start < n - 1: # end point must stay within the trajectory
            best = start # in case we could not link any other point

            for end in range(start+1, n):
                # find the furthest point so the segment is still within the tolerance
                if not self._is_segment_valid(
                    trajectory, 
                    start, 
                    end, 
                    start_time
                ):
                    continue
                
                best = end
            
            if best == start: # even the transiton within the trajectory is invalid => planning error
                raise RuntimeError("No valid segment found")
            
            q_start = trajectory[start][1]
            q_end = trajectory[best][1]

            current_time += self.robot_motion_model.predict_duration(
                q_start,
                q_end
            )

            compressed.append(trajectory[best])
            start = best # next iteration is started with the last point

        return compressed
    
    def _compress_rdp(
        self,
        trajectory : Trajectory,
        start_time : float
    ) -> Trajectory:
        raise NotImplementedError
    
    def _is_segment_valid(
        self,
        start: SearchState,
        end: SearchState,
        q_start: np.ndarray,
        q_end: np.ndarray,
        start_time: float,
        duration: float
    ) -> bool:

        if not np.isfinite(duration) or duration <= 0.0:
            return False

        if end.s <= start.s:
            return False

        path = self.problem.space.path

        boundaries = path.cumulative_lengths

        crossed = np.any(
            (boundaries > start.s + 1e-9) &
            (boundaries < end.s - 1e-9) 
        )

        if crossed:
            return False

        n_steps = max(
            2,
            int(np.ceil(duration / self.sample_dt))
        )
        s_prev = start.s
        for alpha in np.linspace(0.0, 1.0, n_steps + 1):

            q = q_start + alpha * (q_end - q_start)

            if not np.all(np.isfinite(q)):
                return False

            if not self.problem.robot.in_limits(q):
                return False

            timestamp = start_time + alpha * duration

            maze_pose = self.problem.motion_model.predict(timestamp)
            hoop_pose = self.problem.robot.get_hoop_pose(q)

            # Transform hoop to maze coordinates
            hoop_pose_maze = maze_pose.inverse() * hoop_pose

            # Find closest point on the maze
            s = path.inverse(
                hoop_pose_maze,
                s_min=start.s,
                s_max=end.s
            )

            if s < s_prev - 0.001:
                return False

            s_prev = s

            desired_position = path.get_position(s)

            error = np.linalg.norm(
                hoop_pose_maze.translation - desired_position
            )

            if not np.isfinite(error) or error > self.position_tolerance:
                return False

        return True

    def compress_checkpoints(
        self,
        checkpoints: list[SearchState],
        start_time: float,
        q_ref: np.ndarray,
        plan_checkpoints: Callable[
            [list[SearchState], float, np.ndarray],
            list[tuple[float, np.ndarray]]
        ]
    ) -> list[tuple[float, np.ndarray]]:

        if not checkpoints:
            return []

        trajectory = [(0.0, q_ref.copy())]

        start = 0
        elapsed = 0.0
        q_start = q_ref.copy()

        n = len(checkpoints)

        while start < n - 1:

            for end in range(n - 1, start, -1):

                # Plan direct motion to candidate checkpoint
                try:
                    segment = plan_checkpoints(
                        [checkpoints[start], checkpoints[end]],
                        start_time + elapsed,
                        q_start
                    )
                except (ValueError, RuntimeError):
                    continue

                duration, q_end = segment[-1]

                if not self._is_segment_valid(
                    start=checkpoints[start],
                    end=checkpoints[end],
                    q_start=q_start,
                    q_end=q_end,
                    start_time=start_time + elapsed,
                    duration=duration
                ):
                    continue

                # Valid shortcut found
                elapsed += duration
                trajectory.append((elapsed, q_end.copy()))

                q_start = q_end
                start = end

                break

            else:
                raise RuntimeError(
                    f"No valid shortcut from checkpoint {start}"
                )

        return trajectory

    def _is_configuration_valid(
        self,
        state : SearchState,
        q : np.ndarray,
        t : float
    ) -> bool:
        if not self.problem.robot.in_limits(q):
            return False
        if not self.problem.space.in_bounds(state):
            return False

        desired_pose = self.problem.get_pose(
            state,
            timestamp=t
        )
        actual_pose = self.problem.robot.get_hoop_pose(q)

        error = np.linalg.norm(
            desired_pose.translation -
            actual_pose.translation
        )

        return bool(error <= self.position_tolerance)