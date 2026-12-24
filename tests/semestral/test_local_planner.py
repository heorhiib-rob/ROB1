import unittest
from unittest.mock import Mock

import numpy as np

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from semestral.planner.global_planner import GlobalPlanner
from semestral.planner.local_planner import LocalPlanner
from semestral.planner.trajectory import Line


class TestLocalPlanner(unittest.TestCase):
    def setUp(self):
        self.global_planner = GlobalPlanner([Line.from_t([0, 0, 0], [0.3, 0, 0])])
        self.model = Mock()
        self.model.predict.side_effect = lambda timestamp: SE3(
            [timestamp - 10.0, 2.0, 3.0], SO3.rz(np.pi / 2)
        )

    def test_sampling_speed_horizon_and_frame_transformation(self):
        self.global_planner.progress = 0.04
        planner = LocalPlanner(self.global_planner, self.model, max_speed=0.1, horizon=0.45, dt=0.2)
        waypoints = planner.plan(start_time=10.0)

        np.testing.assert_allclose([t for t, _ in waypoints], [0.0, 0.2, 0.4])
        for i, (t, pose) in enumerate(waypoints):
            expected_x_in_maze = 0.3 - (0.04 + 0.1 * t)
            np.testing.assert_allclose(
                pose.translation, [t, 2 + expected_x_in_maze, 3], atol=1e-10
            )
            # Reverse line tangent is -X in the maze, -Y in the robot frame.
            np.testing.assert_allclose(pose.rotation.rot[:, 2], [0, -1, 0], atol=1e-10)
            self.assertAlmostEqual(self.model.predict.call_args_list[i].args[0], 10 + t)

        self.assertAlmostEqual(self.global_planner.progress, 0.04)

    def test_includes_final_pose_when_reachable_within_horizon(self):
        # Regression: reaching the end must not suppress the final waypoint.
        self.model.predict.side_effect = None
        self.model.predict.return_value = SE3()
        self.global_planner.progress = 0.265
        planner = LocalPlanner(self.global_planner, self.model, max_speed=0.1, horizon=1.0, dt=0.2)

        waypoints = planner.plan(start_time=10.0)

        self.assertTrue(waypoints)
        np.testing.assert_allclose(waypoints[-1][1].translation, [0, 0, 0], atol=1e-10)
        self.assertLessEqual(waypoints[-1][0], planner.horizon)
        for (t1, p1), (t2, p2) in zip(waypoints, waypoints[1:]):
            self.assertGreater(t2, t1)
            self.assertLessEqual(
                np.linalg.norm(p2.translation - p1.translation),
                planner.max_speed * (t2 - t1) + 1e-10,
            )

    def test_returns_empty_when_path_is_already_complete(self):
        self.global_planner.progress = self.global_planner.path.total_length
        self.assertEqual(LocalPlanner(self.global_planner, self.model).plan(10.0), [])
        self.model.predict.assert_not_called()

    def test_invalid_parameters(self):
        for name in ("max_speed", "horizon", "dt"):
            for value in (0.0, -0.1):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        LocalPlanner(self.global_planner, self.model, **{name: value})
