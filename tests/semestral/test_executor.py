import unittest
from unittest.mock import Mock, patch

import numpy as np

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from semestral.control.executor import Executor
from semestral.planner.global_planner import GlobalPlanner
from semestral.planner.trajectory import Line


class TestExecutor(unittest.TestCase):
    def setUp(self):
        self.robot = Mock()
        self.robot.get_q.return_value = np.zeros(6)
        self.robot.in_limits.side_effect = lambda q: np.all(np.abs(q) <= 1.0)
        self.global_planner = Mock()
        self.local_planner = Mock()
        self.local_planner.max_speed = 0.02
        self.model = Mock()
        self.model.predict.return_value = SE3()
        self.camera = Mock()
        self.executor = Executor(
            self.robot, self.global_planner, self.local_planner, self.model, self.camera
        )

    def test_update_progress_converts_robot_pose_to_maze_frame(self):
        self.model.predict.return_value = SE3([0.4, -0.2, 0.1], SO3.rz(np.pi / 2))
        self.robot.get_hoop_pose.return_value = SE3([0.38, -0.17, 0.15], SO3.rz(np.pi / 2))

        with patch("semestral.control.executor.time.perf_counter", return_value=10.0):
            self.executor.update_progress()

        self.model.predict.assert_called_once_with(10.0)
        actual = self.global_planner.update_progress.call_args.args[0]
        np.testing.assert_allclose(actual.translation, [0.03, 0.02, 0.05], atol=1e-10)
        np.testing.assert_allclose(actual.rotation.rot, np.eye(3), atol=1e-10)

    def test_model_update_rejects_stale_or_insufficient_data(self):
        self.camera.is_fresh.return_value = False
        self.assertFalse(self.executor.update_model())
        self.camera.get_measurements.assert_not_called()

        self.camera.is_fresh.return_value = True
        for times in (np.array([0.0, 2.0]), np.array([0.0, 0.5, 1.0])):
            self.camera.get_measurements.return_value = (times, [SE3() for _ in times])
            self.assertFalse(self.executor.update_model())

        self.model.fit.assert_not_called()

    def test_model_update_uses_fresh_sufficient_measurements(self):
        times = np.array([10.0, 11.0, 12.0])
        poses = [SE3(), SE3(), SE3()]
        self.camera.is_fresh.return_value = True
        self.camera.get_measurements.return_value = (times, poses)
        self.model.fit.return_value = True

        self.assertTrue(self.executor.update_model())
        self.camera.check_health.assert_called_once()
        actual_times, actual_poses = self.model.fit.call_args.args
        np.testing.assert_array_equal(actual_times, times)
        self.assertIs(actual_poses, poses)

    def test_plan_joint_trajectory_chains_ik_reference(self):
        waypoints = [(0.0, SE3([0, 0, 0])), (0.1, SE3([0.01, 0, 0]))]
        q1, q2 = np.full(6, 0.02), np.full(6, 0.04)
        self.local_planner.plan.return_value = waypoints
        self.robot.solve_ik.side_effect = [q1, q2]

        with patch("semestral.control.executor.time.perf_counter", return_value=12.0):
            actual = self.executor.plan_joint_trajectory()

        self.local_planner.plan.assert_called_once_with(12.0)
        self.assertEqual([t for t, _ in actual], [0.0, 0.1])
        np.testing.assert_allclose(actual[0][1], q1)
        np.testing.assert_allclose(actual[1][1], q2)
        calls = self.robot.solve_ik.call_args_list
        np.testing.assert_allclose(calls[0].args[1], np.zeros(6))
        np.testing.assert_allclose(calls[1].args[1], q1)
        self.assertIs(calls[0].args[0], waypoints[0][1])
        self.assertIs(calls[1].args[0], waypoints[1][1])

    def test_approach_and_entry_follow_path_tangent(self):
        planner = GlobalPlanner([Line.from_t([0, 0, 0], [0.2, 0, 0])])
        self.executor.global_planner = planner
        self.model.predict.return_value = SE3([0.4, 0.1, 0.2], SO3.rz(np.pi / 2))
        self.robot.solve_ik.return_value = np.zeros(6)

        self.executor.approach(distance=0.04)
        approach = self.robot.solve_ik.call_args.args[0]
        np.testing.assert_allclose(approach.translation, [0.4, 0.34, 0.2], atol=1e-10)

        self.robot.solve_ik.reset_mock()
        entry = self.executor.plan_entry(distance=0.04)
        poses = [call.args[0] for call in self.robot.solve_ik.call_args_list]
        self.assertGreater(len(entry), 1)
        np.testing.assert_allclose(poses[0].translation, approach.translation, atol=1e-10)
        np.testing.assert_allclose(poses[-1].translation, [0.4, 0.3, 0.2], atol=1e-10)
        self.assertAlmostEqual(entry[0][0], 0.0)
        self.assertAlmostEqual(entry[-1][0], 2.0)
        for previous, current in zip(poses, poses[1:]):
            self.assertLessEqual(np.linalg.norm(current.translation - previous.translation), 0.005 + 1e-10)

    def test_trajectory_validation_accepts_valid_sequence(self):
        trajectory = [(0.0, np.full(6, 0.04)), (0.1, np.full(6, 0.08))]
        self.assertTrue(self.executor.validate_trajectory(trajectory))

    def test_trajectory_validation_rejects_invalid_sequence(self):
        q = np.zeros(6)
        cases = {
            "empty": [],
            "nonfinite configuration": [(0.0, np.full(6, np.nan))],
            "joint limits": [(0.0, np.full(6, 1.1))],
            "excessive first step": [(0.0, np.full(6, 0.2))],
            "excessive subsequent step": [(0.0, q), (0.1, np.full(6, 0.2))],
            "nonfinite time": [(np.nan, q)],
            "negative time": [(-0.1, q)],
            "duplicate time": [(0.1, q), (0.1, q)],
            "decreasing time": [(0.2, q), (0.1, q)],
        }
        for name, trajectory in cases.items():
            with self.subTest(case=name):
                self.assertFalse(self.executor.validate_trajectory(trajectory))

    def test_trajectory_validation_rejects_wrong_joint_vector_shape(self):
        # Regression: NumPy broadcasting must not accept a single joint as six.
        self.assertFalse(self.executor.validate_trajectory([(0.0, np.array([0.02]))]))

    def test_camera_is_stopped_when_execution_fails(self):
        with patch.object(self.executor, "_execute", side_effect=RuntimeError("test")):
            with self.assertRaisesRegex(RuntimeError, "test"):
                self.executor.execute()

        self.camera.start.assert_called_once()
        self.camera.stop.assert_called_once()
