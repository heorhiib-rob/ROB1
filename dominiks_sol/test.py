
import cv2
import numpy as np
import matplotlib.pyplot as plt

from se3 import SE3
from so3 import SO3

from camera import Camera
from planner import Planner, tr4_reversed


# ============================================================
# Visualization
# ============================================================

def plot_robot_trajectory(planner, T_robot_maze):

    distances = np.linspace(
        0.0,
        planner.length(),
        200
    )

    points = np.array([
        planner.get_robot_pose(
            s, T_robot_maze
        ).translation
        for s in distances
    ])

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        label="Hoop trajectory"
    )

    ax.scatter(*points[0], color="green", label="Start")
    ax.scatter(*points[-1], color="red", label="End")

    ax.set_xlabel("Robot X [m]")
    ax.set_ylabel("Robot Y [m]")
    ax.set_zlabel("Robot Z [m]")

    ax.set_title("Trajectory in robot coordinates")

    ax.set_box_aspect([1, 1, 1])
    ax.legend()
    ax.grid()

    plt.show()


# ============================================================
# Transformation test
# ============================================================

def test_maze_rotation(planner, T_robot_maze):

    print("\n=== MAZE ROTATION TEST ===")

    angle = np.pi / 2

    # Simulated rotation of maze around its own origin
    T_maze_rotation = SE3(
        translation=np.zeros(3),
        rotation=SO3.exp(
            np.array([0.0, 0.0, angle])
        )
    )

    # New maze pose in robot coordinates
    # Složíme transformace v homogenní podobě
    T_rotated_matrix = (
        T_robot_maze.homogeneous()
        @ T_maze_rotation.homogeneous()
    )

    # Převedeme výsledek zpět na SE3
    T_robot_maze_rotated = SE3(
        translation=T_rotated_matrix[:3, 3],
        rotation=SO3(T_rotated_matrix[:3, :3])
    )

    s = planner.length() / 2

    original = planner.get_robot_pose(
        s, T_robot_maze
    )

    rotated = planner.get_robot_pose(
        s, T_robot_maze_rotated
    )

    maze_pose = planner.get_pose(s)

    print("Original robot position:")
    print(np.round(original.translation, 5))

    print("\nRotated robot position:")
    print(np.round(rotated.translation, 5))

    print("\nMaze position (unchanged):")
    print(np.round(maze_pose.translation, 5))

    print("\nPosition difference:")
    print(
        np.linalg.norm(
            rotated.translation - original.translation
        ),
        "m"
    )

    assert np.allclose(
        maze_pose.translation,
        planner.get_pose(s).translation
    )

    assert not np.allclose(
        original.translation,
        rotated.translation
    )

    print("\nMaze rotation test PASSED.")


# ============================================================
# Printing
# ============================================================

def print_pose(label, pose):

    print(f"\n{label}")

    print("Position [m]:")
    print(np.round(pose.translation, 6))

    print("Homogeneous matrix:")
    print(np.round(pose.homogeneous(), 6))


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Initialize camera
    # --------------------------------------------------------

    camera = Camera(
        robot=None,
        homography_path="calibration_dataset/homography.npy",
        maze_z=0.0
    )

    # --------------------------------------------------------
    # 2. Load image
    # --------------------------------------------------------

    img = cv2.imread("aruco_dataset/image_001.png")

    if img is None:
        raise RuntimeError("Could not load image.")

    # --------------------------------------------------------
    # 3. Detect markers
    # --------------------------------------------------------

    markers, output = camera.detect_aruco(
        img=img,
        expected_ids=[1, 2]
    )

    print("Detected markers:", list(markers.keys()))

    if not camera.validate_markers(markers):
        raise RuntimeError("Marker validation failed.")

    # --------------------------------------------------------
    # 4. Calculate transformation
    # --------------------------------------------------------

    T_robot_maze = camera.get_maze_transformation(img)

    if T_robot_maze is None:
        raise RuntimeError("Could not calculate maze transformation.")

    print_pose(
        "T_robot_maze",
        T_robot_maze
    )

    # --------------------------------------------------------
    # 5. Create planner
    # --------------------------------------------------------

    planner = Planner(tr4_reversed)

    print("\n=== PLANNER ===")
    print(f"Trajectory length: {planner.length():.6f} m")

    # --------------------------------------------------------
    # 6. Sample trajectory
    # --------------------------------------------------------

    number_of_points = 21

    distances = np.linspace(
        0.0,
        planner.length(),
        number_of_points
    )

    print("\n=== TRAJECTORY IN ROBOT COORDINATES ===")

    for i, s in enumerate(distances):

        T_maze_hoop = planner.get_pose(s)

        T_robot_hoop = planner.get_robot_pose(
            s,
            T_robot_maze
        )

        print(f"\nPoint {i}")
        print(f"Progress: {s:.4f} m")

        print(
            "Maze position:",
            np.round(T_maze_hoop.translation, 5)
        )

        print(
            "Robot position:",
            np.round(T_robot_hoop.translation, 5)
        )

        print(
            "Curvature:",
            planner.get_curvature(s),
            "1/m"
        )

    # --------------------------------------------------------
    # 7. Start and end poses
    # --------------------------------------------------------

    print_pose(
        "START - ROBOT FRAME",
        planner.get_robot_pose(
            0.0,
            T_robot_maze
        )
    )

    print_pose(
        "END - ROBOT FRAME",
        planner.get_robot_pose(
            planner.length(),
            T_robot_maze
        )
    )

    # --------------------------------------------------------
    # 8. Simulate maze rotation
    # --------------------------------------------------------

    test_maze_rotation(
        planner,
        T_robot_maze
    )

    # --------------------------------------------------------
    # 9. Plot trajectory
    # --------------------------------------------------------

    plot_robot_trajectory(
        planner,
        T_robot_maze
    )

    # --------------------------------------------------------
    # 10. Show camera detection
    # --------------------------------------------------------

    cv2.imshow("Maze detection", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
