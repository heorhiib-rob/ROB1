import time
import numpy as np

from camera import Camera
from planner import Planner, tr3_reversed
from camera_calibration import move
from record_maze import record_maze_motion
from motion_model import fit_maze_motion, predict_maze_transform
from trajectory import generate_checkpoints
from calibrate_robot import load_speed_model
from trajectory_planner import plan_trajectory
from execute_trajectory import execute_trajectory
from ctu_crs import CRS97
from se3 import SE3
from so3 import SO3

def print_maze_pose(T, title):
    print(f"\n=== {title} ===")
    print("Position [m]:")
    print(T[:3, 3])
    print("Position [mm]:")
    print(T[:3, 3] * 1000)
    print("Rotation:")
    print(T[:3, :3])


if __name__ == "__main__":

    robot = CRS97()

    try:
        robot.initialize(home=False)
        robot.soft_home()

        camera = Camera(
            robot=robot,
            homography_path="calibration_dataset/homography.npy",
            maze_z=0.1,
        )

        planner = Planner(tr3_reversed)
        speed_model = load_speed_model()

        # 1. Record maze motion
        print("1")
        records = record_maze_motion(
            camera=camera,
            duration=5.0,
        )
        rot = SO3(rotation_matrix = np.array([
                    [0,-1,0],
                    [-1,0,0],
                    [0,0,-1]
                ]))
        pos = SE3(translation=np.array([0.5, 0.0, 0.3]),
                    rotation = rot)
        move(robot, pos)
        # Výpis poslední naměřené pozice bludiště.
        T_measured = records["transforms"][-1]
        print_maze_pose(T_measured, "LAST MEASURED MAZE POSE")

        # 2. Fit motion model
        print("2")
        motion_model = fit_maze_motion(records)

        print("\n=== MOTION MODEL ===")
        print(f"Initial angle: {np.rad2deg(motion_model['theta0']):.2f} deg")
        print(f"Angular velocity: {np.rad2deg(motion_model['omega']):.2f} deg/s")
        print(f"Rotation center [mm]: {motion_model['center'] * 1000}")
        print(f"Offset [mm]: {motion_model['offset'] * 1000}")
        print(f"Z [mm]: {motion_model['z'] * 1000}")
        print(f"Fit residual: {motion_model['residual'] * 1000:.2f} mm")

        # 3. Generate checkpoints
        print("3")
        checkpoints = generate_checkpoints(
            planner=planner,
            step=0.01,
        )

        # 4. Try different start times
        now = time.perf_counter()

        start_times = np.arange(
            now + 1.0,
            now + 10.0,
            0.25,
        )

        plan = None
        print("4")

        for start_time in start_times:
            plan = plan_trajectory(
                robot=robot,
                checkpoints=checkpoints,
                motion_model=motion_model,
                speed_model=speed_model,
                start_time=start_time,
            )

            if plan is not None:
                break

        if plan is None:
            raise RuntimeError("No feasible trajectory found.")

        # Výpis predikované pozice bludiště při zahájení trajektorie.
        T_predicted = predict_maze_transform(
            motion_model,
            plan["start_time"],
        )
        print_maze_pose(T_predicted, "PREDICTED MAZE POSE AT START")

        # Výpis predikované pozice bludiště při dosažení prvního a posledního bodu.
        for index in [0, -1]:
            waypoint = plan["waypoints"][index]

            T = predict_maze_transform(
                motion_model,
                waypoint["timestamp"],
            )

            print_maze_pose(
                T,
                f"PREDICTED MAZE POSE AT WAYPOINT {index}",
            )

        # 5. Execute
        result = execute_trajectory(
            robot=robot,
            plan=plan,
        )

        print("\n=== EXECUTION ===")
        print(f"Planned: {plan['total_duration']:.3f} s")
        print(f"Actual:  {result['actual_duration']:.3f} s")

    finally:
        robot.close()