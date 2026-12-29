import os
import json
import cv2
import numpy as np

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3

# ============================================================
# Configuration
# ============================================================

# Transformation from robot flange to the center of the hoop.
# Hoop center is 13.5 cm along negative flange X.
T_FLANGE_HOOP = SE3(
    translation=np.array([-0.135, 0.0, 0.0])
).homogeneous()

def detect_hoop_center(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)
    height, width = gray.shape[:2]

    candidates = []

    for threshold_type in (
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    ):
        _, binary = cv2.threshold(
            blurred, 0, 255, threshold_type
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            if perimeter == 0 or area < 20:
                continue

            circularity = 4 * np.pi * area / perimeter**2

            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / max(h, 1)

            if (
                circularity > 0.65
                and 0.65 < aspect_ratio < 1.5
                and area < 0.5 * height * width
            ):
                cx = x + w / 2
                cy = y + h / 2

                score = circularity * np.sqrt(area)
                candidates.append((score, cx, cy))

    if not candidates:
        return None

    _, cx, cy = max(candidates, key=lambda c: c[0])

    return cx, cy


def save_image(robot, output_dir="aruco_dataset"):
    os.makedirs(output_dir, exist_ok=True)

    image = robot.grab_image()

    if image is None:
        print("Nepodařilo se získat obrázek.")
        return

    # Název podle počtu již uložených obrázků.
    index = len([
        f for f in os.listdir(output_dir)
        if f.endswith(".png")
    ])

    filename = f"image_{index:03d}.png"
    path = os.path.join(output_dir, filename)

    cv2.imwrite(path, image)

    print(f"Obrázek uložen: {path}")


def collect_calibration_dataset(
    robot,
    output_dir="calibration_dataset",
    x_range=(0.55, 0.35),
    y_range=(-0.19, 0.18),
    z=0.08,
    step=0.04,
    target_rotation=None,
):
    """
    Collect calibration images and corresponding hoop positions.

    For each position:
        1. Move the robot using move().
        2. Calculate actual hoop center using FK.
        3. Capture and save the original image.
        4. Save the actual hoop position to metadata.json.
    """

    os.makedirs(output_dir, exist_ok=True)

    if target_rotation is None:
        target_rotation = np.array([
            [0, -1,  0],
            [-1, 0,  0],
            [0,  0, -1]
        ])

    # Generate grid.
    xs = np.arange(
        min(x_range),
        max(x_range) + step / 2,
        step
    )

    ys = np.arange(
        y_range[0],
        y_range[1] + step / 2,
        step
    )

    # Serpentine ordering.
    positions = []

    for i, x in enumerate(xs):
        row_ys = ys if i % 2 == 0 else ys[::-1]

        for y in row_ys:
            positions.append([x, y, z])

    metadata = []

    for i, target_position in enumerate(positions):

        print(f"\nPosition {i + 1}/{len(positions)}")
        print("Target:", target_position)

        # Desired hoop pose.
        target_hoop = SE3(
            translation=np.array(target_position),
            rotation=SO3(target_rotation)
        )

        # Move robot.
        move(robot, target_hoop)

        # Actual joint configuration.
        q_actual = robot.get_q()

        # Calculate actual hoop center using FK.
        T_BASE_FLANGE = robot.fk(q_actual)

        T_BASE_HOOP = (
            T_BASE_FLANGE @ T_FLANGE_HOOP
        )

        actual_position = T_BASE_HOOP[:3, 3]

        # Capture original image.
        image = robot.grab_image()

        if image is None:
            print("WARNING: No image received. Skipping.")
            continue

        # Save original image without modifications.
        image_filename = f"image_{i:03d}.png"

        image_path = os.path.join(
            output_dir,
            image_filename
        )

        if not cv2.imwrite(image_path, image):
            print("WARNING: Could not save image. Skipping.")
            continue

        # Save metadata.
        metadata.append({
            "image": image_filename,
            "target_position": target_position,
            "actual_position": actual_position.tolist(),
            "joint_configuration": q_actual.tolist()
        })

        print("Actual hoop position:", actual_position)
        print("Saved:", image_filename)

    # Save metadata.
    metadata_path = os.path.join(
        output_dir,
        "metadata.json"
    )

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nDataset saved.")
    print("Number of samples:", len(metadata))
    print("Output directory:", output_dir)

    return metadata

def calculate_homography(
    dataset_dir="calibration_dataset",
    output_path="calibration_dataset/homography.npy"
):

    metadata_path = os.path.join(dataset_dir, "metadata.json")

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    image_points = []
    world_points = []

    for sample in metadata:

        image_path = os.path.join(
            dataset_dir,
            sample["image"]
        )

        image = cv2.imread(image_path)

        if image is None:
            print("Could not load:", image_path)
            continue

        # Detect hoop center in image.
        center = detect_hoop_center(image)

        if center is None:
            print("Hoop not detected:", sample["image"])
            continue

        u, v = center

        # Actual hoop position in robot coordinates.
        x, y = sample["actual_position"][:2]

        image_points.append([u, v])
        world_points.append([x, y])

        print(
            f"{sample['image']}: "
            f"image=({u:.1f}, {v:.1f}), "
            f"world=({x:.4f}, {y:.4f})"
        )

    image_points = np.array(image_points, dtype=np.float32)
    world_points = np.array(world_points, dtype=np.float32)

    if len(image_points) < 4:
        raise RuntimeError(
            f"Not enough valid calibration points: {len(image_points)}"
        )

    # Image coordinates -> robot world coordinates.
    H, status = cv2.findHomography(
        image_points,
        world_points,
        cv2.RANSAC,
        0.005
    )

    if H is None:
        raise RuntimeError("Homography estimation failed.")

    inliers = status.ravel().astype(bool)

    # Reprojection error.
    projected = cv2.perspectiveTransform(
        image_points.reshape(-1, 1, 2),
        H
    ).reshape(-1, 2)

    errors = np.linalg.norm(
        projected - world_points,
        axis=1
    )

    print("\nHomography:")
    print(H)

    print("\nValid samples:", len(image_points))
    print("Inliers:", np.sum(inliers), "/", len(inliers))

    print(
        "Mean reprojection error [m]:",
        np.mean(errors[inliers])
    )

    print(
        "Max reprojection error [m]:",
        np.max(errors[inliers])
    )

    np.save(output_path, H)

    print("\nHomography saved to:", output_path)

    return H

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
    T_BASE_HOOP = hoop.homogeneous().copy()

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


from ctu_crs import CRS97
if __name__ == "__main__":
    robot = CRS97()
    robot.initialize(home=False)
    robot.soft_home()
    rot = SO3(rotation_matrix = np.array([
                    [0,-1,0],
                    [-1,0,0],
                    [0,0,-1]
                ]))
    pos = SE3(translation=np.array([0.5, 0.0, 0.3]),
                rotation = rot)
    move(robot, pos)
    collect_calibration_dataset(robot)
    calculate_homography()
    robot.close()