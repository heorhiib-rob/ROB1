import unittest

import numpy as np

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from semestral.perception.motion_model import MotionModel


class TestMotionModel(unittest.TestCase):
    def test_fit_and_extrapolate_rotating_maze_across_angle_wrap(self):
        timestamps = np.linspace(100.0, 106.0, 25)
        center = np.array([0.45, -0.12])
        offset = np.array([0.035, -0.02])
        theta0 = 3.0
        z = 0.1

        # Test both directions of rotation and crossing the +/-pi discontinuity.
        for omega in (0.65, -0.65):
            with self.subTest(omega=omega):
                initial_angle = np.copysign(theta0, omega)
                model = MotionModel()
                poses = []

                for timestamp in timestamps:
                    theta = initial_angle + omega * (timestamp - timestamps[0])
                    R = SO3.rz(theta)
                    xy = center + R.rot[:2, :2] @ offset
                    poses.append(SE3([*xy, z], R))

                self.assertTrue(model.fit(timestamps, poses))
                self.assertTrue(model.fitted)
                self.assertAlmostEqual(model.omega, omega)
                np.testing.assert_allclose(model.center, center, atol=1e-8)
                np.testing.assert_allclose(model.offset, offset, atol=1e-8)

                # Predict at a timestamp outside the fitting interval.
                timestamp = 108.0
                theta = initial_angle + omega * (timestamp - timestamps[0])
                expected_R = SO3.rz(theta)
                expected_xy = center + expected_R.rot[:2, :2] @ offset
                actual = model.predict(timestamp)

                np.testing.assert_allclose(actual.translation, [*expected_xy, z], atol=1e-8)
                np.testing.assert_allclose(actual.rotation.rot, expected_R.rot, atol=1e-8)

    def test_stationary_maze_uses_mean_position(self):
        model = MotionModel()
        positions = np.array([
            [0.400, 0.100, 0.100],
            [0.402, 0.099, 0.101],
            [0.398, 0.101, 0.099],
        ])
        poses = [SE3(p, SO3.rz(0.7)) for p in positions]

        self.assertTrue(model.fit(np.array([50.0, 51.0, 52.0]), poses))
        self.assertTrue(model.fitted)
        self.assertEqual(model.omega, 0.0)
        np.testing.assert_allclose(model.offset, [0, 0], atol=1e-8)

        prediction = model.predict(100.0)
        np.testing.assert_allclose(prediction.translation, positions.mean(axis=0), atol=1e-8)
        np.testing.assert_allclose(prediction.rotation.rot, SO3.rz(0.7).rot, atol=1e-8)

    def test_fit_requires_equal_lengths_and_at_least_three_measurements(self):
        for timestamps, poses in [
            (np.array([]), []),
            (np.array([0.0, 1.0]), [SE3(), SE3()]),
            (np.array([0.0, 1.0, 2.0]), [SE3(), SE3()]),
        ]:
            with self.subTest(n_t=len(timestamps), n_p=len(poses)):
                model = MotionModel()
                self.assertFalse(model.fit(timestamps, poses))
                self.assertFalse(model.fitted)
