import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from semestral.perception.camera import Camera


class TestCamera(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "homography.npy"

        # Non-affine synthetic homography (pixel -> robot XY).
        H = np.array([
            [0.002, 0.0003, -0.12],
            [0.0, 0.0015, 0.08],
            [0.0005, -0.0002, 1.0],
        ])
        np.save(path, H)
        self.camera = Camera(Mock(), homography_path=path, maze_z=0.1)

    def _project_to_image(self, xy):
        point = np.linalg.solve(self.camera.homography, np.r_[xy, 1.0])
        return point[:2] / point[2]

    def test_homogeneous_point_conversion(self):
        actual = self.camera.convert_point([100, 50])
        np.testing.assert_allclose(actual, [0.095 / 1.04, 0.155 / 1.04], atol=1e-10)

    def test_marker_pair_recovers_known_maze_pose(self):
        expected = SE3([0.4, -0.1, 0.1], SO3.rz(0.8))
        markers = {}

        for marker_id, xy in self.camera.marker_positions.items():
            robot_point = expected.act(np.r_[xy, 0.0])
            markers[marker_id] = {"center": self._project_to_image(robot_point[:2])}

        self.camera.detect_aruco = Mock(return_value=(markers, None))
        actual = self.camera.get_maze_transformation(img=np.zeros((1, 1, 3)))

        self.assertIsNotNone(actual)
        np.testing.assert_allclose(actual.homogeneous(), expected.homogeneous(), atol=1e-8)

    def test_missing_marker_returns_no_pose(self):
        for markers in ({}, {1: {"center": np.array([10.0, 20.0])}}):
            with self.subTest(ids=list(markers)):
                self.camera.detect_aruco = Mock(return_value=(markers, None))
                self.assertIsNone(self.camera.get_maze_transformation(img=np.zeros((1, 1, 3))))

    def test_missing_image_returns_no_pose(self):
        # Regression: detect_aruco() may return None if the camera has no image.
        self.camera.get_img = Mock(return_value=None)
        self.assertIsNone(self.camera.get_maze_transformation())

    def test_marker_distance_rejects_bad_geometry(self):
        self.camera.homography = np.eye(3)
        p1, p2 = self.camera.marker_positions[1], self.camera.marker_positions[2]
        good = {1: {"center": p1}, 2: {"center": p2}}
        bad = {1: {"center": p1}, 2: {"center": p1}}

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.camera.validate_markers(good))
            self.assertFalse(self.camera.validate_markers(bad))
            self.assertFalse(self.camera.validate_markers({}))

    def test_buffer_ages_measurements_and_reports_readiness(self):
        self.camera.get_img = Mock(return_value=np.zeros((1, 1, 3)))
        self.camera.get_maze_transformation = Mock(return_value=SE3())

        for i, t in enumerate((10.0, 12.0, 16.0, 16.5)):
            with patch("semestral.perception.camera.time.perf_counter", return_value=t):
                self.assertTrue(self.camera.update())

            if i < 3:
                self.assertFalse(self.camera.buffer_ready())

        timestamps, poses = self.camera.get_measurements()
        np.testing.assert_allclose(timestamps, [12.0, 16.0, 16.5])
        self.assertEqual(len(poses), 3)
        self.assertTrue(self.camera.buffer_ready())

        with patch("semestral.perception.camera.time.perf_counter", return_value=16.6):
            self.assertTrue(self.camera.is_fresh())
        with patch("semestral.perception.camera.time.perf_counter", return_value=16.8):
            self.assertFalse(self.camera.is_fresh())

    def test_failed_detection_does_not_add_measurements(self):
        self.camera.get_img = Mock(return_value=None)
        self.camera.get_maze_transformation = Mock(return_value=None)

        self.assertFalse(self.camera.update())
        self.camera.get_maze_transformation.assert_not_called()

        self.camera.get_img.return_value = np.zeros((1, 1, 3))
        self.assertFalse(self.camera.update())
        self.assertEqual(len(self.camera.buffer), 0)

    def test_worker_failure_is_propagated(self):
        self.camera.update = Mock(side_effect=ValueError("test worker failure"))
        # Run synchronously: no actual background thread or camera is needed.
        self.camera._worker()

        self.assertTrue(self.camera._stop_event.is_set())
        with self.assertRaisesRegex(RuntimeError, "Camera worker failed") as err:
            self.camera.check_health()
        self.assertIsInstance(err.exception.__cause__, ValueError)
