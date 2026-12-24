import unittest

import numpy as np

from robotics_toolbox.core.se3 import SE3
from semestral.planner.mazes import TRAJECTORIES
from semestral.planner.path import Path
from semestral.planner.trajectory import Arc, Line


class TestPath(unittest.TestCase):
    def setUp(self):
        self.line = Line.from_t([0, 0, 0], [1, 0, 0])
        self.arc = Arc(SE3([1, 0, 0]), np.array([1, 2, 0]), np.array([0, 0, 1]), np.pi / 2)
        self.path = Path([self.line, self.arc])

    def test_distance_parameter_boundaries_and_clamping(self):
        self.assertAlmostEqual(self.path.total_length, 1 + np.pi)
        np.testing.assert_allclose(self.path.cumulative_lengths, [0, 1, 1 + np.pi])

        for s, expected in [
            (-0.5, [0, 0, 0]),
            (0.4, [0.4, 0, 0]),
            (1, [1, 0, 0]),
            (1 + np.pi, [3, 2, 0]),
            (10, [3, 2, 0]),
        ]:
            with self.subTest(s=s):
                np.testing.assert_allclose(self.path.get_position(s), expected, atol=1e-10)
                np.testing.assert_allclose(self.path.get_pose(s).translation, expected, atol=1e-10)

    def test_arc_length_derivatives(self):
        s = 1 + np.pi / 2
        c = np.sqrt(0.5)
        np.testing.assert_allclose(self.path.get_derivative(s), [c, c, 0], atol=1e-10)
        np.testing.assert_allclose(self.path.get_second_derivative(s), [-c / 2, c / 2, 0], atol=1e-10)
        self.assertAlmostEqual(self.path.get_curvature(s), 0.5)
        self.assertAlmostEqual(np.linalg.norm(self.path.get_tangent(s)), 1.0)
        np.testing.assert_allclose(self.path.get_derivative(0.5), [1, 0, 0])

    def test_inverse_projects_to_closest_segment(self):
        self.assertAlmostEqual(self.path.inverse(SE3([0.25, -0.2, 0.1])), 0.25)
        s = 1 + np.pi / 2
        p = self.path.get_position(s) + [0, 0, 0.3]
        self.assertAlmostEqual(self.path.inverse(SE3(p)), s)

    def test_inverse_respects_search_window_on_overlapping_segments(self):
        line = self.line
        path = Path([line, line.reverse()])
        pose = SE3([0.2, 0.1, 0.0])

        self.assertAlmostEqual(path.inverse(pose, 0.0, 0.5), 0.2)
        self.assertAlmostEqual(path.inverse(pose, 1.5, 2.0), 1.8)
        self.assertAlmostEqual(path.inverse(pose, 0.4, 0.8), 0.4)
        self.assertAlmostEqual(path.inverse(pose, 1.1, 1.5), 1.5)

    def test_rejects_invalid_paths_and_search_interval(self):
        with self.assertRaises(ValueError):
            Path([])
        with self.assertRaises(ValueError):
            Path([Line.from_t([0, 0, 0], [0, 0, 0])])
        with self.assertRaises(ValueError):
            Path([self.line, Line.from_t([2, 0, 0], [3, 0, 0])])
        with self.assertRaises(ValueError):
            self.path.inverse(SE3([0, 0, 0]), 0.8, 0.2)

    def test_all_defined_mazes_form_continuous_paths(self):
        # The real dimensions of the mazes are verified in experiments, not here.
        for name, segments in TRAJECTORIES.items():
            with self.subTest(maze=name):
                path = Path(segments)
                self.assertGreater(path.total_length, 0)
                np.testing.assert_allclose(
                    path.get_position(path.total_length),
                    segments[-1].get_position(1),
                    atol=1e-10,
                )
