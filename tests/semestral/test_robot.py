
    
  
import unittest
from unittest.mock import Mock

import numpy as np

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from semestral.control.robot import Robot


class TestRobot(unittest.TestCase):
    def setUp(self):
        self.driver = Mock()
        self.robot = Robot(self.driver)

    def test_orient_hoop(self):
        pose = SE3(
            translation=np.array([0.3, 0.4, 0.5]),
            rotation=SO3.rz(0.7),
        )

        actual = self.robot.orient_hoop(pose)

        # The projected vector towards the robot base is [-0.3, -0.4, 0].
        expected_R = np.array([
            [-0.6,  0.8, 0.0],
            [-0.8, -0.6, 0.0],
            [ 0.0,  0.0, 1.0],
        ])

        np.testing.assert_allclose(actual.translation, pose.translation, atol=1e-8)
        np.testing.assert_allclose(actual.rotation.rot, expected_R, atol=1e-8)

    def test_orient_hoop_parallel_to_normal(self):
        pose = SE3(
            translation=np.array([0.0, 0.0, 0.4]),
            rotation=SO3.rz(0.5),
        )

        actual = self.robot.orient_hoop(pose)

        np.testing.assert_allclose(
            actual.homogeneous(), pose.homogeneous(), atol=1e-8
        )

    def test_solve_ik_transforms_goal_and_selects_valid_solution(self):
        target = SE3(
            translation=np.array([0.3, 0.4, 0.5]),
            rotation=SO3(),
        )

        q_ref = np.zeros(6)
        invalid = np.zeros(6)
        near = np.full(6, 0.1)
        far = np.full(6, 0.5)

