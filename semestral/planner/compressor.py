import numpy as np
from enum import Enum

from semestral.control.robot_motion_model import RobotMotionModel
from semestral.planner.search.state import SearchState
from semestral.planner.search.problem import SearchProblem

type TrajectoryPoint = tuple[SearchState, np.ndarray]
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

        self.sample_dt = 0.1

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
                    break
                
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
        trajectory : Trajectory,
        start : int,
        end : int,
        start_time : float
    ) -> bool:
        start_state, q_start = trajectory[start]
        end_state, q_end = trajectory[end]

        duration = self.robot_motion_model.predict_duration(
            q_start,
            q_end
        )

        n_steps = max(2, np.ceil(duration/self.sample_dt))

        for alpha in np.linsapce(0.0, 1.0, n_steps+1):
            dt = alpha * self.sample_dt

            state = self.problem.space.interpolate(
                start_state, end_state, alpha
            )

            cfg = self.robot_motion_model.predict_q(
                q_start, q_end, dt
            )

            if not self._is_configuration_valid(
                state, cfg, start_time + dt
            ):
                return False

        return True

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

        maze_pose = self.problem.motion_model.predict(t)

        desired_pose = maze_pose * self.problem.space.get_pose(state)
        actual_pose = self.problem.robot.get_hoop_pose(q)

        error = np.linalg.norm(
            desired_pose.translation -
            actual_pose.translation
        )

        return error <= self.position_tolerance