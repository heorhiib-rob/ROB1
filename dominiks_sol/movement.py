
import numpy as np

from ctu_crs import CRS97
from se3 import SE3
from so3 import SO3
from camera_calibration import collect_calibration_dataset, save_image

# ============================================================
# Configuration
# ============================================================

# Transformation from robot flange to the center of the hoop.
# Hoop center is 13.5 cm along negative flange X.
T_FLANGE_HOOP = SE3(
    translation=np.array([-0.135, 0.0, 0.0])
).homogeneous()


# ============================================================
# Movement
# ============================================================

def move(robot, hoop):
    """
    Move the robot so that the center of the hoop reaches
    the requested position and orientation, while allowing
    free rotation around the hoop's local Z axis.

    Parameters
    ----------
    robot : CRS97
        Initialized robot.

    hoop : SE3
        Desired pose of the hoop center in the robot base frame.

    Returns
    -------
    np.ndarray
        Selected joint configuration.

    Raises
    ------
    RuntimeError
        If no valid IK solution exists.
    """

    # Desired hoop pose in the robot base frame.
    T_BASE_HOOP = hoop.homogeneous()

    # Current joint configuration.
    q_current = robot.get_q()

    # Search rotation around the local Z axis.
    angles = np.deg2rad(np.arange(0, 360, 5))

    best_q = None
    best_score = float("inf")
    best_angle = None

    # Try all possible hoop orientations.
    for angle in angles:
        c = np.cos(angle)
        s = np.sin(angle)

        R = np.eye(4)
        R[:3, :3] = np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])

        # Desired hoop pose with additional rotation
        # around its local Z axis.
        T_TARGET_HOOP = T_BASE_HOOP @ R

        # Calculate the required flange pose.
        T_TARGET_FLANGE = (
            T_TARGET_HOOP @ np.linalg.inv(T_FLANGE_HOOP)
        )

        # Inverse kinematics.
        solutions = robot.ik(T_TARGET_FLANGE)

        if solutions is None:
            continue

        # Evaluate all IK solutions.
        for q in solutions:

            # Check joint limits.
            if not robot.in_limits(q):
                continue

            # Calculate shortest angular distance
            # for revolute joints.
            delta = q - q_current
            score = np.linalg.norm(delta)

            # Keep the closest valid solution.
            if score < best_score:
                best_score = score
                best_q = q.copy()
                best_angle = angle

    # No valid solution found.
    if best_q is None:
        raise RuntimeError(
            "No valid IK solution found for the requested hoop pose."
        )

    print("Selected hoop rotation [deg]:",
          np.rad2deg(best_angle))

    print("Selected joint configuration:")
    print(best_q)

    print("Joint configuration distance:")
    print(best_score)

    # Execute movement.
    robot.move_to_q(best_q)
    robot.wait_for_motion_stop()

    # Verify the resulting hoop pose using forward kinematics.
    T_BASE_FLANGE_ACTUAL = robot.fk(robot.get_q())

    T_BASE_HOOP_ACTUAL = (
        T_BASE_FLANGE_ACTUAL @ T_FLANGE_HOOP
    )

    print("\nRequested hoop position:")
    print(T_BASE_HOOP[:3, 3])

    print("\nActual hoop position:")
    print(T_BASE_HOOP_ACTUAL[:3, 3])

    print("\nPosition error [m]:")
    print(
        np.linalg.norm(
            T_BASE_HOOP[:3, 3] -
            T_BASE_HOOP_ACTUAL[:3, 3]
        )
    )

    return best_q


# ============================================================
# Main
# ============================================================

def main():

    robot = CRS97()

    try:
        robot.initialize(home=False)
        robot.soft_home()

        save_image(robot)

    finally:
        robot.close()


if __name__ == "__main__":
    main()
