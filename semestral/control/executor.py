import numpy as np
import time

from collections import deque

from semestral.perception import MotionModel, Camera
from .robot import Robot
from .robot_motion_model import RobotMotionModel
from semestral.planner import GlobalPlanner, LocalPlanner, Line, TrajectoryCompressor, CompressorAlgorithm
from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3

from semestral.planner.search.space import SearchSpace
from semestral.planner.search.problem import SearchProblem
from semestral.planner.search.state import SearchState
from semestral.planner.search.rrt import RRT
from semestral.planner.search.search_path import SearchPath
from semestral.planner.compressor import Trajectory, TrajectoryPoint

class Executor:
    def __init__(
            self,
            robot : Robot,
            global_planner : GlobalPlanner,
            local_planner : LocalPlanner,
            motion_model : MotionModel,
            robot_motion_model : RobotMotionModel,
            camera : Camera
    ) -> None:
        self.robot = robot
        self.global_planner = global_planner
        self.local_planner = local_planner
        self.motion_model = motion_model
        self.camera = camera
        self.robot_motion_model = robot_motion_model

        self.compressor : TrajectoryCompressor | None = None

        # planned but not sent to driver [absolute timestamp, progress, cfg]
        self.pending : deque[tuple[float, float, np.ndarray]] = deque()
        # sent but not comfired on arrival [absolute timestamp, progress, cfg]
        self.sent : deque[tuple[float, float, np.ndarray]] = deque()

        self.sent_progress : float          = 0.0  # last sent progress
        self.sent_end_time : float | None   = None # expected arrival time
        self.sent_end_q : np.ndarray | None = None # configuration at the endpoint
        self.sent_start_q : np.ndarray | None = None # starting point of local trajectory

        #* motion  model
        self.last_model_timestamp : float | None = None

    # * Updates

    def update_progress(self) -> None:
        hoop_pose = self.robot.get_hoop_pose()
        T_BM = self.motion_model.predict(time.perf_counter())

        hoop_pose_maze = T_BM.inverse() * hoop_pose
        self.global_planner.update_progress(hoop_pose_maze)

    def update_model(self) -> bool:
        self.camera.check_health()
        if not self.camera.is_fresh():
            return False
        
        timestamps, poses = self.camera.get_measurements()

        if len(timestamps) < 3:
            return False

        if timestamps[-1] - timestamps[0] < 2.0:
            return False

        if timestamps[-1] == self.last_model_timestamp:
            return False

        success = self.motion_model.fit(timestamps, poses)

        if success:
            self.last_model_timestamp = float(timestamps[-1])

        return success 

    # * Planning

    def plan_joint_trajectory(
            self,
            start_time : float | None = None,
            start_progress : float | None = None,
            q_ref : np.ndarray | None = None
        ) -> list[tuple[float, np.ndarray]]:

        start_t = start_time if start_time is not None else time.perf_counter()
        waypoints = self.local_planner.plan(
            start_t,
            start_progress
        )

        cfg_ref = self.robot.get_q() if q_ref is None else q_ref
        joint_trajectory = []

        for timestamp, pose in waypoints:
            print(
                f"t={timestamp:.3f}"
                f"p={pose.translation}"
                f"normal={pose.rotation.rot[:, 2]}"
            )
            cfg = self.robot.solve_ik(
                pose,
                cfg_ref,
                orient=False
            )

            joint_trajectory.append((timestamp, cfg))
            cfg_ref = cfg

        return joint_trajectory

    def plan_entry(
            self,
            start_time : float,
            distance: float = 0.04,
            q_ref: np.ndarray | None = None
            ) -> list[tuple[float, np.ndarray]]:

        q_ref = self.robot.get_q() if q_ref is None else q_ref

        problem = self.local_planner.search_problem

        if problem is None:
            raise RuntimeError("Search problem is not initialized")

        state = self.global_planner.get_state(0.0)

        start_pose = problem.space.get_pose(state)
        tangent = self.global_planner.path.get_tangent(0.0)

        n_steps = max(1, int(np.ceil(distance / 0.005)))

        duration = distance / self.local_planner.max_speed
        trajectory = []

        for alpha in np.linspace(0.0, 1.0, n_steps + 1):

            timestamp = float(alpha * duration)

            pose_maze = SE3(
                translation=(
                    start_pose.translation
                    - (1.0 - alpha) * distance * tangent
                ),
                rotation=start_pose.rotation
            )

            pose_robot = problem.transform_pose(
                pose_maze,
                state.phi,
                start_time + timestamp
            )

            q = self.robot.solve_ik(
                pose_robot,
                q_ref,
                orient=False
            )

            trajectory.append((timestamp, q))
            q_ref = q

        return trajectory


    # ! queues
    def replan_pending(self) -> bool:
        start_time = self.sent_end_time
        start_progress = self.sent_progress
        q_ref = self.sent_end_q

        if start_time is None or q_ref is None:
            return False

        if self.compressor is None:
            raise RuntimeError("Compressor is not initalized")


        local_trajectory = self.plan_joint_trajectory(
            start_time=start_time,
            start_progress=start_progress,
            q_ref=q_ref
        )

        if len(local_trajectory) < 2:
            return False

        # start with last commited cfg
        local_trajectory[0] = (0.0, q_ref.copy())

        if not self.validate_trajectory(
            trajectory=local_trajectory,
            q_ref=self.sent_end_q,
            check_start=True
        ):
            return False

        # convert to compressor trajectory
        trajectory : Trajectory = []
        speed = self.local_planner.max_speed
        length = self.global_planner.path.total_length

        for t, cfg in local_trajectory:
            progress = min(start_progress + t * speed, length)
            state = self.global_planner.get_state(progress)

            trajectory.append((state, cfg))

        # Compress
        compressed = self.compressor.compress(trajectory, start_time)

        # Build new pending
        new_pending = deque()

        for state, cfg in compressed[1:]:
            timestamp = start_time + (
                state.s - start_progress
            ) / speed

            new_pending.append((timestamp, state.s, cfg))

        self.pending = new_pending

        return True

    def update_sent(self, max_error : float = 1e-3) -> None:
        if len(self.sent) == 0:
            return

        if self.sent_start_q is None:
            raise RuntimeError("Sent queue is not initialized")
    
        q_prev = self.sent_start_q        

        q_acctual = self.robot.get_q()

        best_idx = 0
        best_err = float("inf")

        for idx, (_, _, q_next) in enumerate(self.sent):
            param, error = self.project_to_segment(
                q_acctual,
                q_prev,
                q_next
            )

            if param >= 0.0 and param < 1.0: # inside the segment
                if best_err > error:
                    best_err = error
                    best_idx = idx
            
            q_prev = q_next

        if best_err > max_error:
            return 

        for _ in range(best_idx):
            _, _, self.sent_start_q = self.sent.popleft()

    @staticmethod
    def project_to_segment(
        q : np.ndarray, # to be projected
        q_start : np.ndarray,
        q_end : np.ndarray
    ) -> tuple[float, float]:

        if q_start.shape != q_end.shape or q_start.shape != q.shape:
            raise ValueError("Configuration shape mismatch")
        
        d = q_end - q_start
        len_sq = d @ d

        if len_sq < 1e-12:
            return -1, -1

        proj_param = (q - q_start).T @ d / len_sq
        proj_param = np.clip(proj_param, 0.0, 1.0)

        q_proj = q_start + proj_param * d

        error = np.linalg.norm(q_proj - q)

        return float(proj_param), float(error)

    def send_pending(self, max_sent : int = 4) -> None:
        if len(self.sent) >= max_sent:
            return

        if self.sent_end_time is None:
            raise RuntimeError("Sent queue is not initialized")

        while self.pending and len(self.sent) < max_sent:
            timestamp, progress, cfg = self.pending[0]

            min_time = timestamp - self.sent_end_time

            if min_time <= 0.0 or not np.isfinite(min_time):
                raise ValueError("min time has to be positive finite number")
            
            self.robot.move_to_q(
                cfg,
                min_time = min_time
            )

            self.sent.append(self.pending.popleft())

            self.sent_end_q = cfg
            self.sent_end_time = timestamp
            self.sent_progress = progress

    # * Executing
    def initialize(self) -> None:
        start = time.perf_counter()

        while not self.camera.buffer_ready():
            self.camera.check_health()

            if time.perf_counter() - start > 10.0:
                raise TimeoutError(
                    "Camera buffer initialization timed out"
                )

            time.sleep(0.01)

        if not self.update_model():
            raise RuntimeError("Motion model initialization failed")

    def approach(
            self, 
            arrival_time : float,
            distance : float = 0.04
        ) -> np.ndarray:
        problem = self.local_planner.search_problem

        if problem is None:
            raise RuntimeError("Search problem is not initialized")

        state = self.global_planner.get_state(0.0)
        start_pose = problem.space.get_pose(state)
        
        tangent = self.global_planner.path.get_tangent(0.0)

        approach_translation = start_pose.translation - distance*tangent
        approach_pose = SE3(
            translation = approach_translation,
            rotation = start_pose.rotation
        )

        approach_pose = problem.transform_pose(
            approach_pose,
            state.phi,
            arrival_time
        )

        q_ref = self.global_planner.get_q_ref(0.0)

        approach_q = self.robot.solve_ik(
            approach_pose,
            q_ref,
            orient=False
        )

        return approach_q

    def execute_trajectory(
            self,
            trajectory : list[tuple[float, np.ndarray]]
    ) -> float:
        if not trajectory :
            return 0.0

        start = time.perf_counter()

        for (t_prev, _), (t,cfg) in zip(trajectory, trajectory[1:]):
            self.robot.move_to_q(
                cfg,
                min_time = t - t_prev
            )

        self.robot.wait()

        elapsed = time.perf_counter() - start
        return elapsed

    def validate_trajectory(
            self,
            trajectory : list[tuple[float, np.ndarray]],
            max_joint_step : float = 0.1,
            q_ref : np.ndarray | None = None, # last planned configuration
            check_start : bool = False
        ) -> bool:
        if not trajectory:
            return False
        if check_start and trajectory[0][0] != 0.0:
            return False
        
        q_prev = self.robot.get_q() if q_ref is None else q_ref
        t_prev = -float("inf")
        for timestamp, cfg in trajectory:
            if cfg.shape != q_prev.shape:
                return False
            if not np.all(np.isfinite(cfg)):
                return False
            if not self.robot.in_limits(cfg):
                return False

            if not np.isfinite(timestamp):
                return False

            if timestamp < 0 or timestamp <= t_prev:
                return False

            if check_start and timestamp == 0.0:
                if not np.allclose(cfg, q_prev, atol=1e-2, rtol=0.0):
                    return False

                t_prev = timestamp
                continue

            delta = np.abs(cfg - q_prev)
            if np.any(delta > max_joint_step):
                print(f"[Validation] Time : {timestamp}")
                print(f"[Validation] Delta : {np.rad2deg(delta)}")
                print(f"[Validation] Prev q : {q_prev}")
                print(f"[Validation] Targ q : {cfg}")
                return False
            
            t_prev = timestamp
            q_prev = cfg

        return True

    def plan_global(self, start_time : float) -> bool:
        space = SearchSpace(
            self.global_planner.path,
            clearance=0.005,
            rotation_scale=0.135
        )

        problem = SearchProblem(
            space,
            self.robot,
            self.motion_model,
            start_time,
            self.local_planner.max_speed
        )

        initial = problem.find_start(self.robot.get_q())

        if initial is None:
            return False

        start, q_start = initial

        rrt = RRT(problem)

        trajectory = rrt.plan(start, q_start)
        if trajectory is None:
            return False

        search_path = SearchPath(space, trajectory)

        self.global_planner.set_search_path(search_path)

        self.local_planner.set_search_problem(problem)
        self.compressor = TrajectoryCompressor(
            robot_motion_model=self.robot_motion_model, 
            position_tolerance=0.01, 
            search_problem=problem,
            algorithm=CompressorAlgorithm.GREEDY
        )

        return True

    def prepare(
            self,
            entry_start_time : float,
            distance : float = 0.04
    ) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]]:
        entry_duration = distance / self.local_planner.max_speed
        global_start_time = entry_start_time + entry_duration

        if not self.plan_global(global_start_time):
            raise RuntimeError("Global planning failed")

        approach_q = self.approach(
            arrival_time=entry_start_time,
            distance=distance
        )

        entry_trajectory = self.plan_entry(
            start_time=entry_start_time,
            distance=distance,
            q_ref=approach_q
        )


        if not self.validate_trajectory(
            entry_trajectory,
            q_ref=approach_q,
            check_start=True
        ):
            raise RuntimeError("Entry trajectory validation failed")

        q_end = entry_trajectory[-1][1]
        q_start = self.global_planner.get_q_ref(0.0)

        if not np.allclose(q_end, q_start, atol=1e-3, rtol=0.0):
            raise RuntimeError("Entry does not match global trajectory")

        return approach_q, entry_trajectory


    def plan_checkpoints(
            self,
            checkpoints : list[SearchState],
            start_time : float,
            q_ref : np.ndarray
    ) -> list[tuple[float, np.ndarray]]:
        """
        Gets checkpoints and returns joint cfgs
        with rotation compensation
        """

        problem = self.local_planner.search_problem

        if problem is None:
            raise RuntimeError("Search problem is not initialized")

        if not checkpoints:
            return []

        q_prev = q_ref
        elapsed = 0.0 # we need time only fir compensation of rotation

        trajectory = [(0.0, q_prev.copy())]
        for state in checkpoints[1:]:
            duration = 0.0

            for _ in range(50):
                pose = problem.get_pose(
                    state, 
                    timestamp=start_time + duration + elapsed
                )

                q = self.robot.solve_ik(
                    pose,
                    q_prev,
                    orient=False
                )

                predicted = self.robot_motion_model.predict_duration(
                    q_prev,
                    q
                )

                if not np.isfinite(predicted) or predicted <= 0.0:
                    raise RuntimeError("Invalid predicted duration")

                if abs(predicted - duration) < 0.005:
                    duration = predicted
                    break

                duration = predicted

            else:
                raise RuntimeError("Motion prediction did not converge")

            elapsed += duration
            trajectory.append((elapsed, q.copy()))
            q_prev = q
        
        return trajectory


    def execute_checkpoints(
            self,
            trajectory : list[tuple[float, np.ndarray]]
    ) -> float:
        start = time.perf_counter()

        for _, q in trajectory[1:]:
            self.robot.move_to_q(q)

        self.robot.wait()

        return time.perf_counter() - start

    def execute_passage(
            self,
            entry : list[tuple[float, np.ndarray]],
            trajectory : list[tuple[float, np.ndarray]]
    ) -> float:
        
        start = time.perf_counter()

        for (t_prev, _), (t, q) in zip(entry, entry[1:]):
            self.robot.move_to_q(
                q,
                min_time=t - t_prev
            )

        self.execute_checkpoints(trajectory)

        return time.perf_counter() - start
    
    def _execute(
            self
    ) -> None:

        # Initialize
        self.global_planner.reset()
        self.last_model_timestamp = None

        self.initialize()

        entry_start_time = time.perf_counter() + 30.0 # margin for approach

        approach_q, entry_trajectory = self.prepare(
            entry_start_time=entry_start_time
        )

        global_start_time = entry_start_time + entry_trajectory[-1][0]
        checkpoints = self.global_planner.get_checkpoints(step=0.01)

        if self.compressor is None:
            raise RuntimeError("Compressor is not initialized")

        trajectory = self.compressor.compress_checkpoints(
            checkpoints=checkpoints,
            start_time=global_start_time,
            q_ref=entry_trajectory[-1][1],
            plan_checkpoints=self.plan_checkpoints
        )

        print(f"Original commands: {len(checkpoints) - 1}")
        print(f"Compressed commands: {len(trajectory) - 1}")

        approach_duration = self.robot_motion_model.predict_duration(
            self.robot.get_q(),
            approach_q
        )

        print(f"Entry time : {entry_start_time}")
        print(f"Approach duration : {approach_duration}")

        departure_time = entry_start_time - approach_duration - 3.0# margin

        print(f"Departure : {departure_time}")
        print(f"Now : {time.perf_counter()}")

        if time.perf_counter() > departure_time:
            raise RuntimeError("Not enough time for approach")

        time.sleep(max(0.0, departure_time - time.perf_counter()))

        # Approach
        self.robot.move_to_q(approach_q)
        self.robot.wait()

        if not self.validate_trajectory(
            entry_trajectory,
            check_start=True
        ):
            raise RuntimeError("Robot is not ready for entry")

        if time.perf_counter() > entry_start_time:
            raise RuntimeError("Missed entry start time")

        time.sleep(max(0.0, entry_start_time - time.perf_counter()))

        # self.execute_trajectory(entry_trajectory)

        # if not np.allclose(
        #     self.robot.get_q(),
        #     self.global_planner.get_q_ref(0.0),
        #     atol=1e-3,
        #     rtol=0.0
        # ):
        #     raise RuntimeError("Robot did not reach global trajectory start")
        
        # self.update_progress()
        elapsed = self.execute_passage(
            entry_trajectory,
            trajectory
        )

        print(f"Predicted duration: {entry_trajectory[-1][0] + trajectory[-1][0]:.3f} s")
        print(f"Actual duration: {elapsed:.3f} s")
        print(f"Checkpoints: {len(checkpoints)}")
        return



        self.pending.clear()
        self.sent.clear()

        self.sent_end_q = self.robot.get_q()
        self.sent_start_q = self.sent_end_q.copy()

        self.sent_progress = self.global_planner.progress
        self.sent_end_time = time.perf_counter()


        if not self.replan_pending():
            raise RuntimeError("Initial local planning failed")


        # Main loop
        while True:
            self.camera.check_health()

            self.update_sent()
            self.update_progress()

            length = self.global_planner.path.total_length

            if self.sent_progress >= length - 0.01:
                self.robot.wait()
                self.update_progress()

                if not self.global_planner.is_finished():
                    raise RuntimeError("Robot did not reach the endpoint")

                break

            model_utd = self.update_model()
            
            if not model_utd:
                print("[Motion Model] Could not update model")

            if model_utd or not self.pending:
                if not self.replan_pending():
                    self.pending.clear()
                    raise RuntimeError("Local replan failed")

            self.send_pending()

            time.sleep(0.01)
            

    def execute(self) -> None:
        self.camera.start()

        try:
            self._execute()
        finally:
            self.camera.stop()