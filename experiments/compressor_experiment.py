import sys
from unittest.mock import Mock

import numpy as np

from ctu_crs import CRS97

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3

from semestral.control.robot import Robot
from semestral.control.executor import Executor
from semestral.control.robot_motion_model import RobotMotionModel

from semestral.planner.global_planner import GlobalPlanner
from semestral.planner.local_planner import LocalPlanner
from semestral.planner.mazes import TRAJECTORIES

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
    origin = np.array([0.5, 0.4, 0.1])
    omega = 0.5

    motion_model = Mock()

    motion_model.predict.side_effect = lambda t: SE3(
        translation=origin,
        rotation=SO3.rz(omega * t)
    )

    global_planner = GlobalPlanner(
        TRAJECTORIES[maze_name]
    )

    local_planner = LocalPlanner(
        global_planner,
        motion_model
    )

    executor = Executor(
        robot=robot,
        global_planner=global_planner,
        local_planner=local_planner,
        motion_model=motion_model,
        robot_motion_model=robot_motion_model,
        camera=Mock()
    )

    start_time = 0.0

    # Global planning
    if not executor.plan_global(start_time):
        raise RuntimeError("RRT failed")

    checkpoints = global_planner.get_checkpoints(
        step=0.01
    )

    q_start = global_planner.get_q_ref(0.0)

    # Original trajectory
    original = executor.plan_checkpoints(
        checkpoints,
        start_time,
        q_start
    )

    # Compressed trajectory
    if executor.compressor is None:
        raise RuntimeError("Compressor not initialized")

    compressor = executor.compressor

    print("Tolerance:", compressor.position_tolerance)
    print("Sample dt:", compressor.sample_dt)

    print(
        "Same motion model:",
        compressor.problem.motion_model is motion_model
    )
    for i, state in enumerate(checkpoints):
        print(
            f"Checkpoint {i:2d} | "
            f"s={state.s * 1000:6.1f} mm | "
            f"offset={np.hypot(state.u, state.v) * 1000:.2f} mm"
        )

    for i in range(len(original) - 1):

        t_start, q_start = original[i]
        t_end, q_end = original[i + 1]

        valid = executor.compressor._is_segment_valid(
            start=checkpoints[i],
            end=checkpoints[i + 1],
            q_start=q_start,
            q_end=q_end,
            start_time=start_time + t_start,
            duration=t_end - t_start
        )

        print(f"Segment {i} -> {i + 1}: {valid}")

    compressed = executor.compressor.compress_checkpoints(
        checkpoints=checkpoints,
        start_time=start_time,
        q_ref=original[0][1].copy(),
        plan_checkpoints=executor.plan_checkpoints
    )


    t0, q0 = compressed[0]
    t1, q1 = compressed[-1]

    valid = compressor._is_segment_valid(
        start=checkpoints[0],
        end=checkpoints[-1],
        q_start=q0,
        q_end=q1,
        start_time=start_time + t0,
        duration=t1 - t0
    )

    print("Shortcut valid:", valid)


    n_original = len(original) - 1
    n_compressed = len(compressed) - 1

    print("\n=== COMPRESSION RESULTS ===")
    print(f"Maze: {maze_name}")
    print(f"Original commands: {n_original}")
    print(f"Compressed commands: {n_compressed}")

    print(
        f"Compression: "
        f"{100 * (1 - n_compressed / n_original):.1f}%"
    )

    print(f"Original duration: {original[-1][0]:.3f} s")
    print(f"Compressed duration: {compressed[-1][0]:.3f} s")

    print(
        f"Estimated speedup: "
        f"{original[-1][0] / compressed[-1][0]:.2f}x"
    )

    for t, q in compressed:
        assert np.all(np.isfinite(q))
        assert robot.in_limits(q)

        print(f"t={t:.3f}: q={np.round(np.rad2deg(q), 2)}")


    p_start = robot.get_hoop_pose(compressed[0][1]).translation
    p_end = robot.get_hoop_pose(compressed[-1][1]).translation

    print(
        f"TCP displacement: "
        f"{np.linalg.norm(p_end - p_start) * 1000:.2f} mm"
    )

    max_error = 0.0

    for (t0, q0), (t1, q1) in zip(
        compressed,
        compressed[1:]
    ):
        for alpha in np.linspace(0.0, 1.0, 1001):

            t = t0 + alpha * (t1 - t0)
            q = q0 + alpha * (q1 - q0)

            hoop = robot.get_hoop_pose(q)

            maze = motion_model.predict(start_time + t)

            relative_hoop = maze.inverse() * hoop

            s = global_planner.path.inverse(relative_hoop)

            p = global_planner.path.get_position(s)

            error = np.linalg.norm(
                relative_hoop.translation - p
            )

            max_error = max(max_error, float(error))

    print(f"Maximum path error: {max_error * 1000:.3f} mm")

    render_trajectory(
        robot=robot,
        path=global_planner.path,
        motion_model=motion_model,
        trajectory=compressed,
        start_time=start_time
    )

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "A")