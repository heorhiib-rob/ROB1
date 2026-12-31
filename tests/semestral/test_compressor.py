import unittest
from unittest.mock import Mock

import numpy as np

from robotics_toolbox.core.se3 import SE3
from semestral.planner.path import Path
from semestral.planner.trajectory import Line
from semestral.planner.search.space import SearchSpace
from semestral.planner.search.state import SearchState
from semestral.planner.compressor import TrajectoryCompressor


class TestCompressor(unittest.TestCase):

    def make_compressor(self, path: Path):

        robot = Mock()
        robot.in_limits.return_value = True

        # Simplified FK: first three joints are Cartesian coordinates
        robot.get_hoop_pose.side_effect = lambda q: SE3(
            translation=q[:3]
        )

        motion_model = Mock()
        motion_model.predict.return_value = SE3()

        problem = Mock()
        problem.robot = robot
        problem.motion_model = motion_model
        problem.space = SearchSpace(path, clearance=0.005)

        compressor = TrajectoryCompressor(
            robot_motion_model=Mock(),
            position_tolerance=0.005,
            search_problem=problem
        )

        return compressor

    def make_planner(self, path: Path):

        def plan_checkpoints(checkpoints, start_time, q_ref):

            position = path.get_pose(
                checkpoints[-1].s
            ).translation

            q_end = np.zeros(6)
            q_end[:3] = position

            duration = float(
                np.linalg.norm(q_end - q_ref) / 0.1
            )

            return [
                (0.0, q_ref.copy()),
                (duration, q_end)
            ]

        return plan_checkpoints

    def make_checkpoints(self, path: Path):

        return [
            SearchState(s=float(s), phi=0.0)
            for s in np.linspace(
                0.0,
                path.total_length,
                5
            )
        ]

    def test_straight_path(self):

        path = Path([
            Line.from_t(
                np.array([0.0, 0.0, 0.0]),
                np.array([0.2, 0.0, 0.0])
            )
        ])

        compressor = self.make_compressor(path)

        trajectory = compressor.compress_checkpoints(
            checkpoints=self.make_checkpoints(path),
            start_time=0.0,
            q_ref=np.zeros(6),
            plan_checkpoints=self.make_planner(path)
        )

        # Initial configuration + one movement
        self.assertEqual(len(trajectory), 2)

        np.testing.assert_allclose(
            trajectory[-1][1][:3],
            [0.2, 0.0, 0.0]
        )

    def test_corner_path(self):

        path = Path([
            Line.from_t(
                np.array([0.0, 0.0, 0.0]),
                np.array([0.1, 0.0, 0.0])
            ),
            Line.from_t(
                np.array([0.1, 0.0, 0.0]),
                np.array([0.1, 0.1, 0.0])
            )
        ])

        compressor = self.make_compressor(path)

        trajectory = compressor.compress_checkpoints(
            checkpoints=self.make_checkpoints(path),
            start_time=0.0,
            q_ref=np.zeros(6),
            plan_checkpoints=self.make_planner(path)
        )

        # Initial configuration + two movements
        self.assertEqual(len(trajectory), 3)

        # Corner must be preserved
        np.testing.assert_allclose(
            trajectory[1][1][:3],
            [0.1, 0.0, 0.0]
        )


if __name__ == "__main__":
    unittest.main()