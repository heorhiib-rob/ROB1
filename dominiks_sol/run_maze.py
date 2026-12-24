import numpy as np

from ctu_crs import CRS97
from se3 import SE3
from so3 import SO3

from camera import Camera
from planner import Planner, tr3_reversed
from movement import move


# ============================================================
# Configuration
# ============================================================

HOMOGRAPHY_PATH = "calibration_dataset/homography.npy"

TRAJECTORY_STEP = 0.005       # 5 mm
APPROACH_DISTANCE = 0.04      # 4 cm before trajectory start

EXPECTED_MARKERS = [1, 2]


# ============================================================
# Transformations
# ============================================================

def transform_pose(T_A_B: SE3, pose_B: SE3) -> SE3:
    """
    Transform pose from coordinate frame B into frame A.

    T_A_B: transformation from B to A
    pose_B: pose expressed in B
    """
    return T_A_B * pose_B


def get_approach_pose(planner, T_robot_maze):
    """
    Calculate a pose before the trajectory start.

    The approach point is placed opposite to the
    direction of trajectory movement.
    """

    start_pose = planner.get_pose(0.0)

    # Direction in which the hoop enters the maze.
    tangent = planner.trajectory[0].get_tangent(0.0)

    # Move backwards from the trajectory start.
    approach_position = (
        start_pose.translation
        - APPROACH_DISTANCE * tangent
    )

    approach_pose_maze = SE3(
        translation=approach_position,
        rotation=start_pose.rotation
    )

    return transform_pose(
        T_robot_maze,
        approach_pose_maze
    )


# ============================================================
# Trajectory execution
# ============================================================

def get_current_maze_transform(camera):
    """
    Capture a new image and calculate the current
    transformation from maze coordinates to robot coordinates.
    """

    img = camera.get_img()

    if img is None:
        raise RuntimeError("Could not capture camera image.")

    markers, output = camera.detect_aruco(
        img=img,
        expected_ids=EXPECTED_MARKERS
    )

    if not all(marker_id in markers for marker_id in EXPECTED_MARKERS):
        raise RuntimeError(
            f"Missing ArUco markers. Detected: {list(markers.keys())}"
        )

    if not camera.validate_markers(markers):
        raise RuntimeError("ArUco marker validation failed.")

    T_robot_maze = camera.get_maze_transformation(img)

    if T_robot_maze is None:
        raise RuntimeError(
            "Could not calculate current maze transformation."
        )

    return T_robot_maze, output


def execute_trajectory(robot, camera, planner):
    """
    Follow the trajectory while continuously updating
    the maze transformation using the camera.
    """

    print("\n=== TRAJECTORY EXECUTION ===")

    distances = np.arange(
        TRAJECTORY_STEP,
        planner.length(),
        TRAJECTORY_STEP
    )

    distances = np.append(distances, planner.length())

    for i, s in enumerate(distances):

        print(
            f"\nWaypoint {i + 1}/{len(distances)}"
        )
        print(
            f"Progress: {s:.4f} / "
            f"{planner.length():.4f} m"
        )

        # 1. Update maze transformation.
        T_robot_maze, output = get_current_maze_transform(camera)

        # 2. Get the desired hoop pose in maze coordinates.
        T_maze_hoop = planner.get_pose(s)

        # 3. Transform it into the current robot coordinates.
        T_robot_hoop = transform_pose(
            T_robot_maze,
            T_maze_hoop
        )

        print("Current maze position:")
        print(np.round(T_robot_maze.translation, 5))

        print("Target hoop position:")
        print(np.round(T_robot_hoop.translation, 5))

        # 4. Move to the new target.
        move(robot, T_robot_hoop)

    print("\nTrajectory completed.")



# ============================================================
# Main
# ============================================================

def main():

    robot = CRS97()

    try:

        # ----------------------------------------------------
        # 1. Initialize robot and soft home
        # ----------------------------------------------------

        print("Initializing robot...")

        robot.initialize(home=False)
        robot.soft_home()

        # ----------------------------------------------------
        # 2. Initialize camera and planner
        # ----------------------------------------------------

        camera = Camera(
            robot=robot,
            homography_path=HOMOGRAPHY_PATH,
            maze_z=0.0
        )

        planner = Planner(tr3_reversed)

        print(
            f"\nTrajectory length: "
            f"{planner.length():.4f} m"
        )

        # ----------------------------------------------------
        # 3. Detect maze
        # ----------------------------------------------------

        print("\nDetecting maze...")

        T_robot_maze, output = get_current_maze_transform(camera)

        print("\nInitial T_robot_maze:")
        print(np.round(T_robot_maze.homogeneous(), 5))

        # ----------------------------------------------------
        # 4. Calculate approach pose
        # ----------------------------------------------------

        approach_pose = get_approach_pose(
            planner,
            T_robot_maze
        )

        print("\nApproach position:")
        print(np.round(approach_pose.translation, 5))

        # ----------------------------------------------------
        # 5. Move to approach position
        # ----------------------------------------------------

        print("\nMoving to approach position...")

        move(robot, approach_pose)

        # ----------------------------------------------------
        # 6. Update maze transformation again
        # ----------------------------------------------------

        print("\nUpdating maze position...")

        T_robot_maze, output = get_current_maze_transform(camera)

        # ----------------------------------------------------
        # 7. Move to trajectory start
        # ----------------------------------------------------

        start_pose = planner.get_robot_pose(
            0.0,
            T_robot_maze
        )

        print("\nMoving to trajectory start...")
        print(np.round(start_pose.translation, 5))

        move(robot, start_pose)

        # ----------------------------------------------------
        # 8. Execute trajectory with live updates
        # ----------------------------------------------------

        execute_trajectory(
            robot,
            camera,
            planner
        )

        print("\nMaze traversal finished.")

    finally:

        print("\nClosing robot connection...")
        robot.close()


if __name__ == "__main__":
    main()