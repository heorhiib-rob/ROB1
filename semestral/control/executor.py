import numpy as np
import time

from collections import deque

from semestral.perception import MotionModel, Camera
from .robot import Robot
from semestral.planner import GlobalPlanner, LocalPlanner, Line
from robotics_toolbox.core.se3 import SE3


class Executor:
    def __init__(
            self,
            robot : Robot,
            global_planner : GlobalPlanner,
            local_planner : LocalPlanner,
            motion_model : MotionModel,
            camera : Camera
    ) -> None:
        self.robot = robot
        self.global_planner = global_planner
        self.local_planner = local_planner
        self.motion_model = motion_model
        self.camera = camera

        self.waypoint_q : deque[tuple[float, np.ndarray]] = deque()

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

        return self.motion_model.fit(timestamps, poses)

    # * Planning

    def plan_joint_trajectory(
            self
        ) -> list[tuple[float, np.ndarray]]:

        waypoints = self.local_planner.plan(
            time.perf_counter()
        )

        q_ref = self.robot.get_q()
        joint_trajectory = []

        for timestamp, pose in waypoints:
            print(
                f"t={timestamp:.3f}"
                f"p={pose.translation}"
                f"normal={pose.rotation.rot[:, 2]}"
            )
            cfg = self.robot.solve_ik(
                pose,
                q_ref
            )

            joint_trajectory.append((timestamp, cfg))
            q_ref = cfg

        return joint_trajectory

    def plan_entry(
            self,
            distance: float = 0.04
            ) -> list[tuple[float, np.ndarray]]:

        path = self.global_planner.path
        
        start_pose = path.get_pose(0.0)
        tangent = path.get_tangent(0.0)

        approach_pose = SE3(
            translation=start_pose.translation - distance * tangent,
            rotation=start_pose.rotation
        )

        tr = Line(approach_pose, start_pose)

        step = 0.005
        n_step = int(np.ceil(tr.length() / step))

        params = np.linspace(0.0, 1.0, n_step+1)

        q_ref = self.robot.get_q()
        trajectory = []

        T_BM = self.motion_model.predict(time.perf_counter())

        for t in params :
            pose_maze = tr.get_pose(t)
            pose_robot = T_BM * pose_maze

            q = self.robot.solve_ik(pose_robot, q_ref)

            timestamp = t * tr.length() / self.local_planner.max_speed

            trajectory.append((timestamp, q))
            q_ref = q

        return trajectory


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

    def approach(self, distance : float = 0.04) -> np.ndarray:
        start_pose = self.global_planner.path.get_pose(0.0)
        tangent = self.global_planner.path.get_tangent(0.0)

        approach_translation = start_pose.translation - distance*tangent
        approach_pose = SE3(
            translation = approach_translation,
            rotation = start_pose.rotation
        )

        T_BM = self.motion_model.predict(time.perf_counter())

        approach_pose = T_BM * approach_pose
        curr_q = self.robot.get_q()
        approach_q = self.robot.solve_ik(
            approach_pose,
            curr_q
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
            max_joint_step : float = 0.1
        ) -> bool:
        if not trajectory:
            return False
        
        q_prev = self.robot.get_q()
        t_prev = -float("inf")
        for timestamp, cfg in trajectory:
            if cfg.shape != q_prev.shape:
                return False
            if not np.all(np.isfinite(cfg)):
                return False
            if not self.robot.in_limits(cfg):
                return False

            delta = np.abs(cfg - q_prev)
            if np.any(delta > max_joint_step):
                print(f"[Validation] Time : {timestamp}")
                print(f"[Validation] Delta : {np.rad2deg(delta)}")
                print(f"[Validation] Prev q : {q_prev}")
                print(f"[Validation] Targ q : {cfg}")
                return False

            if not np.isfinite(timestamp):
                return False

            if timestamp < 0 or timestamp <= t_prev:
                return False
            
            t_prev = timestamp
            q_prev = cfg

        return True

    def _execute(
            self
    ) -> None:

        # Initialize
        self.global_planner.reset()

        self.initialize()

        # Approach
        approach_q = self.approach()
        if not self.robot.in_limits(approach_q) :
            raise ValueError("Approach cfg is not in limits")

        self.robot.move_to_q(approach_q)
        self.robot.wait()
        print("[RUNTIME] Approach pose")
        self.update_model()
        # Entry
        # ? add camera update
        entry_trajectory = self.plan_entry()
        if not self.validate_trajectory(entry_trajectory):
            raise ValueError("Entry trajectory out of bounds")
        self.execute_trajectory(entry_trajectory)

        # Main loop
        while True:
            self.camera.check_health()

            if not self.update_model():
                print("[Motion Model] Could not update model")
            self.update_progress()

            if self.global_planner.is_finished():
                break

            trajectory = self.plan_joint_trajectory()

            if not trajectory:
                raise RuntimeError("Empty local trajectory")

            if not self.validate_trajectory(trajectory):
                raise ValueError("Local trajectory not in limits")

            elapsed = self.execute_trajectory(trajectory)

            print(
                f"[RUNTIME] Progress : "
                f"{self.global_planner.progress:.4f} m | "
                f"Planner duration : {trajectory[-1][0]}s"
                f"Execution: {elapsed:.3f} s"
            )

    def execute(self) -> None:
        self.camera.start()

        try:
            self._execute()
        finally:
            self.camera.stop()