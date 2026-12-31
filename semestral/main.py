import numpy as np
from ctu_crs import CRS97


from .control import Robot, RobotMotionModel
from .control.executor import Executor
from .perception import Camera, MotionModel
from .planner import LocalPlanner, GlobalPlanner, CompressorAlgorithm, TrajectoryCompressor
from .planner.mazes import TRAJECTORIES


def main(maze_name : str = "C") -> None:
    if maze_name not in TRAJECTORIES:
        raise ValueError("Unknown maze")

    segments = TRAJECTORIES[maze_name]

    driver = CRS97()

    try:
        driver.initialize(home=False)
        driver.soft_home()

        robot = Robot(driver)
        camera = Camera(driver)
        motion_model = MotionModel()
        robot_motion_model = RobotMotionModel(
            "calibration_dataset/robot_speed_model.json"
        )

        global_planner = GlobalPlanner(segments)
        local_planner = LocalPlanner(
            global_planner,
            motion_model
        )

        executor = Executor(
            robot,
            global_planner,
            local_planner,
            motion_model,
            robot_motion_model,
            camera
        )

        input("[READY] Press enter to start sequence ...")

        executor.execute()

        print("Finished")

    finally:
        driver.close()

if __name__ == "__main__":
    main()