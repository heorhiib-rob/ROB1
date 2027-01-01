import sys
from unittest.mock import Mock

import numpy as np

from ctu_crs import CRS97


from semestral.control.robot import Robot
from semestral.control.executor import Executor
from semestral.control.robot_motion_model import RobotMotionModel

from semestral.planner.global_planner import GlobalPlanner
from semestral.planner.mazes import TRAJECTORIES

from semestral.perception.motion_model import MotionModel

from experiments.visualize import render_trajectory


def main(maze_name: str = "A"):

    np.random.seed(0)

    # Real kinematics without hardware connection
    driver = CRS97(tty_dev=None)
    robot = Robot(driver)

    robot.get_q = Mock(
        return_value=driver.q_home.copy()
    )

    robot_motion_model = RobotMotionModel(
        "calibration_dataset/robot_speed_model.json"
    )

    # Simulated maze motion
    origin = np.array([0.48167059, -0.31324833])
    offset = np.array([ 0.21350045, -0.03702107])
    omega = -0.22
    theta0 = np.deg2rad(180)

    print(f"Experiment settings :: ")
    print(f"theta 0 : {theta0}")
    print(f"omega : {omega}")

    motion_model = MotionModel.from_params(
        center=origin,
        offset=offset,
        theta0=theta0,
        omega=omega,
        z = 0.08
    )


    global_planner = GlobalPlanner(
        TRAJECTORIES[maze_name]
    )

    executor = Executor(
        robot=robot,
        global_planner=global_planner,
        motion_model=motion_model,
        robot_motion_model=robot_motion_model,
        camera=Mock()
    )

    start_time, approach_q, trajectory = executor.prepare(
        start_time=0.0
    )

    phase = motion_model.theta0 + motion_model.omega * (
        start_time - motion_model.t0
    )

    n_original = len(global_planner.get_checkpoints(step=0.01)) - 1
    n_compressed = len(trajectory) - 1

    print("\n=== RESULTS ===")
    print(f"Maze: {maze_name}")
    print(f"Start time: {start_time:.3f} s")
    print(f"Selected phase: {np.rad2deg(phase) % 360:.2f} deg")
    print(f"Original commands: {n_original}")
    print(f"Compressed commands: {n_compressed}")
    print(f"Passage duration: {trajectory[-1][0]:.3f} s")

    for t, q in trajectory:
        print(f"t={t:.3f}: q={np.round(np.rad2deg(q), 2)}")

    render_trajectory(
        robot=robot,
        path=global_planner.path,
        motion_model=motion_model,
        trajectory=trajectory,
        start_time=start_time
    )

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "A")