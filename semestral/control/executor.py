import numpy as np
import time

from semestral.perception import MotionModel, Camera
from .robot import Robot
from .robot_motion_model import RobotMotionModel
from semestral.planner import GlobalPlanner, TrajectoryCompressor, CompressorAlgorithm

from semestral.planner.search.space import SearchSpace
from semestral.planner.search.problem import SearchProblem
from semestral.planner.search.state import SearchState
from semestral.planner.search.rrt import RRT
from semestral.planner.search.search_path import SearchPath

class Executor:
    def __init__(
            self,
            robot : Robot,
            global_planner : GlobalPlanner,
            motion_model : MotionModel,
            robot_motion_model : RobotMotionModel,
            camera : Camera
    ) -> None:
        self.robot = robot
        self.global_planner = global_planner

        self.search_problem: SearchProblem | None = None
        self.compressor: TrajectoryCompressor | None = None

        self.motion_model = motion_model
        self.camera = camera
        self.robot_motion_model = robot_motion_model

        self.compressor : TrajectoryCompressor | None = None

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
    

    # * Executing
    def initialize(self) -> None:
        start = time.perf_counter()

        while not self.camera.buffer_ready():
            self.camera.check_health()

            if time.perf_counter() - start > 20.0:
                raise TimeoutError(
                    "Camera buffer initialization timed out"
                )

            time.sleep(0.01)

        if not self.update_model():
            raise RuntimeError("Motion model initialization failed")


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

    def plan_global(self, start_time : float, max_search_time : float = 2.0) -> bool:
        space = SearchSpace(
            self.global_planner.path,
            clearance=0.003,
            rotation_scale=0.135
        )

        problem = SearchProblem(
            space,
            self.robot,
            self.motion_model,
            start_time,
        )

        tic = time.perf_counter()

        initial = problem.find_start(self.robot.get_q())

        print(f"find_start: {time.perf_counter() - tic:.3f}s")

        if initial is None:
            print("[RRT] No valid initial configuration")
            return False

        start, q_start = initial

        print(f"[RRT] Initial state: {start}")
        print(f"[RRT] Initial q: {np.rad2deg(q_start)}")

        print(
            "Start valid:",
            problem.validate_configuration(start, q_start)
        )

        for ds in [0.001, 0.002, 0.005, 0.01]:

            target = SearchState(
                s=start.s + ds,
                phi=start.phi,
                u=start.u,
                v=start.v
            )

            candidates = problem.get_candidates(target)

            edge = problem.connect(start, target, q_start)

            print(
                f"Step: {ds * 1000:.1f} mm | "
                f"IK candidates: {len(candidates)} | "
                f"Connected: {edge is not None}"
            )

            if len(candidates) > 0:
                delta = min(
                    np.max(np.abs(q - q_start))
                    for q in candidates
                )

                print(f"Min joint change: {np.rad2deg(delta):.3f} deg")

        rrt = RRT(
            problem,
            max_time=max_search_time
        )

        tic = time.perf_counter()

        trajectory = rrt.plan(start, q_start)

        print(f"RRT search: {time.perf_counter() - tic:.3f}s")

        if trajectory is None:
            furthest = max(
                (node.state.s for node in rrt.nodes),
                default=0.0
            )

            total = space.path.total_length

            print(f"[RRT] Nodes: {len(rrt.nodes)}")
            print(f"[RRT] Progress: {furthest * 1000:.2f} mm")
            print(f"[RRT] Total: {total * 1000:.2f} mm")
            print(f"[RRT] Completed: {furthest / total:.1%}")
            print(f"[RRT] Boundaries: {space.path.cumulative_lengths}")

            return False
        
        search_path = SearchPath(space, trajectory)

        self.global_planner.set_search_path(search_path)

        self.search_problem = problem
        self.compressor = TrajectoryCompressor(
            robot_motion_model=self.robot_motion_model, 
            position_tolerance=0.04, 
            search_problem=problem,
            algorithm=CompressorAlgorithm.GREEDY
        )

        return True

    def prepare(
        self,
        start_time: float
    ) -> tuple[float, np.ndarray, list[tuple[float, np.ndarray]]]:


        for timeout in [2.0, 4.0]:
            timestamps = self.motion_model.candidate_start_times(start_time)

            print("Candidate times:", timestamps)
            for timestamp in timestamps:

                timestamp = float(timestamp)

                pose = self.motion_model.predict(timestamp)

                print(
                    f"[Planning] t={timestamp:.3f} | "
                    f"yaw={np.rad2deg(np.arctan2(pose.rotation.rot[1, 0], pose.rotation.rot[0, 0])):.2f}"
                )

                if not self.plan_global(timestamp, timeout):
                    continue

                if self.compressor is None:
                    raise RuntimeError("Compressor is not initialized")

                q_approach = self.global_planner.get_q_ref(0.0).copy()

                checkpoints = self.global_planner.get_checkpoints(
                    step=0.01
                )

                try:
                    # Entry must be performed with a more strict tolerance
                    entry_end = self.global_planner.path.cumulative_lengths[1]
                    idx = next(
                        i for i,state in enumerate(checkpoints)
                        if np.isclose(state.s, entry_end)
                    )

                    compressor = self.compressor
                    old_tolerance = compressor.position_tolerance

                    try:
                        compressor.position_tolerance = 0.002
                        entry = compressor.compress_checkpoints(
                            checkpoints=checkpoints[:idx + 1],
                            start_time = timestamp,
                            q_ref = q_approach,
                            plan_checkpoints= self.plan_checkpoints
                        )
                    
                    finally : 
                        compressor.position_tolerance = old_tolerance
                    
                    entry_duration, q_entry_end = entry[-1]

                    passage = self.compressor.compress_checkpoints(
                        checkpoints=checkpoints[idx:],
                        start_time=timestamp + entry_duration,
                        q_ref=q_entry_end,
                        plan_checkpoints=self.plan_checkpoints
                    )

                    trajectory = entry + [
                        (t + entry_duration, q)
                        for t, q in passage[1:]
                    ]

                except (ValueError, RuntimeError) as error:
                    print(f"[Planning] {error}")
                    continue

                return timestamp, q_approach, trajectory

        raise RuntimeError("No feasible starting phase found")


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

        problem = self.search_problem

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
                # time compensation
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
    
    
    def _execute(
            self
    ) -> None:

        runtime_start = time.perf_counter()

        # Initialize
        self.global_planner.reset()
        self.last_model_timestamp = None

        self.initialize()

        start_time = time.perf_counter() + 30.0 # margin for approach

        start_time, approach_q, trajectory = self.prepare(
            start_time=start_time
        )

        approach_duration = self.robot_motion_model.predict_duration(
            self.robot.get_q(),
            approach_q
        )

        print(f"Entry time : {start_time}")
        print(f"Approach duration : {approach_duration}")

        departure_time = start_time - approach_duration - 3.0# margin

        print(f"Departure : {departure_time}")
        print(f"Now : {time.perf_counter()}")

        if time.perf_counter() > departure_time:
            raise RuntimeError("Not enough time for approach")

        # wait for departure
        time.sleep(max(0.0, departure_time - time.perf_counter()))

        # Approach
        self.robot.move_to_q(approach_q)
        self.robot.wait()

        if not np.allclose(
            self.robot.get_q(),
            approach_q,
            atol=1e-2,
            rtol=0.0
        ):
            raise RuntimeError("Robot is not ready for entry")

        print(f"Approached : {time.perf_counter()}")
        
        if time.perf_counter() > start_time:
            raise RuntimeError("Missed entry start time")

        # wait for starting window
        time.sleep(max(0.0, start_time - time.perf_counter()))

        elapsed = self.execute_checkpoints(trajectory)

        print(f"Predicted duration: {trajectory[-1][0]:.3f}s")
        print(f"Actual duration: {elapsed:.3f}s")

        print(f"[RUNTIME] {time.perf_counter() - runtime_start}")
        input("Press ENTER to home")
        self.robot.soft_home()

    def execute(self) -> None:
        self.camera.start()

        try:
            self._execute()
        finally:
            self.camera.stop()