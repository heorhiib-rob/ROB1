"""Contract tests for the Robot adapter; no hardware construction."""
import unittest
from unittest.mock import Mock
import numpy as np
from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from semestral.control.robot import Robot


class TestRobotCandidates(unittest.TestCase):
    def test_filters_solutions_without_overwriting_roll(self):
        driver = Mock()
        good = np.zeros(6)
        other = np.ones(6)*.2
        nonfinite = np.full(6,np.nan)
        out_of_limits = np.full(6,9.)
        driver.ik.return_value = [nonfinite,good,out_of_limits,other]
        driver.in_limits.side_effect = lambda q: bool(np.all(np.abs(q)<=1.))
        robot = Robot(driver)
        robot.flange_to_hoop = SE3([-.135,0.,0.],SO3.ry(.2))
        pose = SE3([.55,-.12,.22],SO3.ry(.6)*SO3.rz(.8))
        robot.orient_hoop = Mock(side_effect=AssertionError('IK must preserve phi'))
        candidates = robot.get_ik_candidates(pose)
        self.assertEqual(len(candidates),2)
        np.testing.assert_array_equal(candidates[0],good)
        np.testing.assert_array_equal(candidates[1],other)
        np.testing.assert_allclose(driver.ik.call_args.args[0],
            (pose*robot.flange_to_hoop.inverse()).homogeneous())
        robot.orient_hoop.assert_not_called()

    def test_no_candidates_is_normal(self):
        driver = Mock()
        driver.ik.return_value = []
        robot = Robot(driver)
        self.assertEqual(robot.get_ik_candidates(SE3()),[])


if __name__ == '__main__':
    unittest.main()
