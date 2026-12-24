import unittest

import numpy as np

from robotics_toolbox.core.se3 import SE3
from semestral.planner.trajectory import Arc, Line


class TestTrajectory(unittest.TestCase):
    def test_line_geometry_and_projection(self):
        line = Line.from_t([1.0, 2.0, 3.0], [4.0, 6.0, 3.0])

        self.assertAlmostEqual(line.length(), 5.0)
        np.testing.assert_allclose(line.get_position(0.25), [1.75, 3.0, 3.0])
        np.testing.assert_allclose(line.get_derivative(0.25), [3.0, 4.0, 0.0])
        np.testing.assert_allclose(line.get_second_derivative(0.25), [0, 0, 0])
        np.testing.assert_allclose(line.get_tangent(0.25), [0.6, 0.8, 0.0])
        self.assertAlmostEqual(line.get_curvature(0.25), 0.0)
        self.assertAlmostEqual(line.inverse(SE3([1.75, 3.0, 9.0])), 0.25)

    def test_arc_geometry_and_signed_angle(self):
        radius = 0.2
        center = np.array([0.3, -0.1, 0.4])

        for angle in (np.pi / 2, -np.pi / 2):
            with self.subTest(angle=angle):
                arc = Arc(
                    SE3(center + [radius, 0, 0]),
                    center,
                    np.array([0.0, 0.0, 2.0]),
                    angle,
                )
                t = 0.6
                theta = angle * t
                radial = radius * np.array([np.cos(theta), np.sin(theta), 0])
                expected_v = radius * angle * np.array(
                    [-np.sin(theta), np.cos(theta), 0]
                )

                self.assertAlmostEqual(arc.length(), radius * abs(angle))
                np.testing.assert_allclose(
                    arc.get_position(t), center + radial, atol=1e-10
                )
                np.testing.assert_allclose(arc.get_derivative(t), expected_v, atol=1e-10)
                np.testing.assert_allclose(
                    arc.get_second_derivative(t), -(angle**2) * radial, atol=1e-10
                )
                self.assertAlmostEqual(arc.get_curvature(t), 1 / radius)
                self.assertAlmostEqual(arc.inverse(SE3(center + radial)), t)

    def test_reverse_preserves_geometry_and_flips_velocity(self):
        primitives = [
            Line.from_t([0, 0, 0], [0, 0, 0.2]),
            Arc(SE3([0.2, 0, 0]), np.zeros(3), np.array([0, 0, 1]), np.pi / 2),
        ]

        for primitive in primitives:
            with self.subTest(primitive=type(primitive).__name__):
                original_start = primitive.get_position(0).copy()
                reversed_ = primitive.reverse()

                for t in (0.0, 0.25, 0.8, 1.0):
                    p = primitive.get_position(1 - t)
                    np.testing.assert_allclose(reversed_.get_position(t), p, atol=1e-10)
                    np.testing.assert_allclose(
                        reversed_.get_derivative(t),
                        -primitive.get_derivative(1 - t),
                        atol=1e-10,
                    )
                    np.testing.assert_allclose(
                        reversed_.get_second_derivative(t),
                        primitive.get_second_derivative(1 - t),
                        atol=1e-10,
                    )
                    self.assertAlmostEqual(reversed_.inverse(SE3(p)), t)
                    self.assertAlmostEqual(
                        reversed_.get_curvature(t), primitive.get_curvature(1 - t)
                    )

                np.testing.assert_allclose(
                    reversed_.reverse().get_position(0), primitive.get_position(0)
                )
                np.testing.assert_allclose(
                    reversed_.get_position(1), primitive.get_position(0)
                )
                np.testing.assert_allclose(primitive.get_position(0), original_start)

    def test_pose_orientation_is_right_handed_and_follows_tangent(self):
        for end in ([0, 0, 1], [0, 0, -1], [1, 2, 3]):
            with self.subTest(end=end):
                line = Line.from_t([0, 0, 0], end)
                R = line.get_pose(0.5).rotation.rot
                np.testing.assert_allclose(R[:, 2], line.get_tangent(0.5), atol=1e-10)
                np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-10)
                self.assertAlmostEqual(np.linalg.det(R), 1.0)
