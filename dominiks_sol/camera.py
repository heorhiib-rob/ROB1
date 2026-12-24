#from ctu_crs import CRS93
import cv2
import numpy as np

from se3 import SE3
from so3 import SO3


class Camera:

    def __init__(
        self,
        robot,
        homography_path="calibration_dataset/homography.npy",
        marker_positions=None,
        maze_z=0.1
    ):
        self.robot = robot
        self.homography = np.load(homography_path)

        # Known marker positions in Maze frame (meters)
        self.marker_positions = marker_positions or {
            1: np.array([0.0375, 0.0375]),
            2: np.array([-0.0375, -0.0375])
        }

        # Constant maze height in Robot frame
        self.maze_z = maze_z

    def get_img(self):
        return self.robot.grab_image()

    def detect_aruco(
        self,
        img=None,
        dictionary_type=cv2.aruco.DICT_4X4_50,
        expected_ids=None
    ):

        if img is None:
            img = self.get_img()

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        dictionary = cv2.aruco.getPredefinedDictionary(
            dictionary_type
        )

        if hasattr(cv2.aruco, "ArucoDetector"):
            parameters = cv2.aruco.DetectorParameters()
            detector = cv2.aruco.ArucoDetector(
                dictionary, parameters
            )
            corners, ids, rejected = detector.detectMarkers(gray)

        else:
            parameters = cv2.aruco.DetectorParameters_create()
            corners, ids, rejected = cv2.aruco.detectMarkers(
                gray, dictionary, parameters=parameters
            )

        if ids is None:
            return {}, img.copy()

        ids = ids.flatten()
        result = {}
        output = img.copy()

        cv2.aruco.drawDetectedMarkers(
            output, corners, ids.reshape(-1, 1)
        )

        for marker_corners, marker_id in zip(corners, ids):

            if expected_ids is not None and marker_id not in expected_ids:
                continue

            pts = marker_corners.reshape(4, 2)
            center = np.mean(pts, axis=0)

            top_indices = np.argsort(pts[:, 1])[:2]
            top_corners = pts[top_indices]

            result[int(marker_id)] = {
                "corners": pts,
                "center": center,
                "top_corners": top_corners
            }

            cv2.circle(
                output,
                tuple(center.astype(int)),
                5,
                (0, 0, 255),
                -1
            )

        return result, output

    def convert_point(self, point):

        point = np.array([point[0], point[1], 1.0])

        world_point = self.homography @ point
        world_point /= world_point[2]

        return world_point[:2]

    def get_maze_transformation(self, img=None):
        """
        Calculates transformation from Maze frame to Robot frame.

        Returns:
            SE3: T_robot_maze

            None: if both markers are not detected.
        """

        markers, _ = self.detect_aruco(
            img=img,
            expected_ids=[1, 2]
        )

        if 1 not in markers or 2 not in markers:
            return None

        # Known marker positions in Maze frame
        p1_maze = self.marker_positions[1]
        p2_maze = self.marker_positions[2]

        # Detected marker positions in Robot frame
        p1_robot = self.convert_point(markers[1]["center"])
        p2_robot = self.convert_point(markers[2]["center"])

        # Direction vectors between markers
        v_maze = p2_maze - p1_maze
        v_robot = p2_robot - p1_robot

        # Calculate rotation around Z axis
        angle_maze = np.arctan2(v_maze[1], v_maze[0])
        angle_robot = np.arctan2(v_robot[1], v_robot[0])

        theta = angle_robot - angle_maze

        rotation = SO3.exp(
            np.array([0.0, 0.0, theta])
        )

        # Calculate translation
        p1_maze_3d = np.array([
            p1_maze[0],
            p1_maze[1],
            0.0
        ])

        p1_robot_3d = np.array([
            p1_robot[0],
            p1_robot[1],
            self.maze_z
        ])

        translation = (
            p1_robot_3d - rotation.act(p1_maze_3d)
        )
        
        res = SE3(
            translation=translation,
            rotation=rotation
        )

        temp = SE3(
            rotation = SO3(np.array([
                [1,0,0],
                [0,1,0],
                [0,0,1]
            ]))
        )

        return res * temp

    def validate_markers(self, markers):

        if 1 not in markers or 2 not in markers:
            return False

        p1 = self.convert_point(markers[1]["center"])
        p2 = self.convert_point(markers[2]["center"])

        measured_distance = np.linalg.norm(p2 - p1)

        expected_distance = np.linalg.norm(
            self.marker_positions[2] -
            self.marker_positions[1]
        )

        error = abs(measured_distance - expected_distance)

        print("\n=== MARKER VALIDATION ===")
        print("Measured distance:", measured_distance, "m")
        print("Expected distance:", expected_distance, "m")
        print("Distance error:", error * 1000, "mm")

        return error < 0.02


"""
       *  *
      *     *
     *
    /\
    ||
    ||
    ||
   ()()
"""
if __name__ == "__main__":

    # Robot is not needed when testing from an image
    robot = None

    camera = Camera(
        robot,
        homography_path="calibration_dataset/homography.npy",
        maze_z=0.0
    )

    # Load image
    img = cv2.imread("aruco_dataset/image_001.png")

    if img is None:
        raise RuntimeError("Could not load image.")

    # Detect markers
    markers, output = camera.detect_aruco(
        img=img,
        expected_ids=[1, 2]
    )

    print("Detected markers:", list(markers.keys()))

    for marker_id, marker in markers.items():

        image_center = marker["center"]
        world_position = camera.convert_point(image_center)

        print(f"\nMarker ID: {marker_id}")
        print("Image center:", image_center)
        print("Robot XY:", world_position)
        print("Maze XY:", camera.marker_positions[marker_id])

    # Calculate maze transformation
    T_robot_maze = camera.get_maze_transformation(img)

    if T_robot_maze is None:
        print("\nERROR: Both ArUco markers were not detected.")

    else:
        print("\nTransformation T_robot_maze:")
        print(T_robot_maze)

        print("\nHomogeneous matrix:")
        print(T_robot_maze.homogeneous())

        # Test transformation of marker positions
        print("\nTransformation verification:")

        for marker_id, marker_position in camera.marker_positions.items():

            marker_maze = np.array([
                marker_position[0],
                marker_position[1],
                0.0
            ])

            marker_robot = T_robot_maze.act(marker_maze)

            marker_detected = camera.convert_point(
                markers[marker_id]["center"]
            )

            print(f"\nMarker {marker_id}:")
            print("Transformed:", marker_robot)
            print("Detected XY:", marker_detected)
            print(
                "Error:",
                np.linalg.norm(
                    marker_robot[:2] - marker_detected
                )
            )

    # Display detected markers
    cv2.imshow("ArUco detection", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
