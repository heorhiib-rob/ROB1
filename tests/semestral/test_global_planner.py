import unittest

import numpy as np

from robotics_toolbox.core.se3 import SE3
from semestral.planner.global_planner import GlobalPlanner
from semestral.planner.trajectory import Line


class TestGlobalPlanner(unittest.TestCase):
    def setUp(self):
        self.segments = [
            Line.from_t([0, 0, 0], [0.1, 0, 0]),
            Line.from_t([0.1, 0, 0], [0.3, 0, 0]),
        ]
        self.planner = GlobalPlanner(self.segments)

    def test_path_runs_from_maze_end_to_start(self):
        p = self.planner
        np.testing.assert_allclose(p.path.get_position(0), [0.3, 0, 0])
        np.testing.assert_allclose(p.path.get_position(0.2), [0.1, 0, 0], atol=1e-10)
        np.testing.assert_allclose(p.path.get_position(p.path.total_length), [0, 0, 0], atol=1e-10)
        np.testing.assert_allclose(self.segments[0].get_position(0), [0, 0, 0])

    def test_progress_forward_and_backward_search_limits(self):
        p = self.planner

        # Actual progress is 0.07 m, but only 0.05 m ahead can be searched.
        p.update_progress(SE3([0.23, 0, 0]))
        self.assertAlmostEqual(p.progress, 0.05)
        p.update_progress(SE3([0.23, 0, 0]))
        self.assertAlmostEqual(p.progress, 0.07)

        # A delayed measurement cannot move progress back by more than 0.02 m.
        p.update_progress(SE3([0.29, 0, 0]))
        self.assertAlmostEqual(p.progress, 0.05)

    def test_remaining_length_boundaries_completion_and_reset(self):
        p = self.planner
        self.assertAlmostEqual(p.get_next_boundary(), 0.2)
        p.progress = p.path.cumulative_lengths[1]
        self.assertAlmostEqual(p.get_next_boundary(), p.path.total_length)
        self.assertAlmostEqual(p.get_remaining_length(), 0.1)

        p.progress = p.path.total_length - 2 * p.endpoint_tol
        self.assertFalse(p.is_finished())
        p.progress = p.path.total_length - p.endpoint_tol / 2
        self.assertTrue(p.is_finished())

        p.reset()
        self.assertEqual(p.progress, 0)
        self.assertFalse(p.is_finished())
