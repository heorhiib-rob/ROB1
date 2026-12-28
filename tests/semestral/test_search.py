"""Offline regression tests. No physical driver, camera or movement."""
import unittest
from unittest.mock import patch

import numpy as np
from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from semestral.planner.search.state import SearchState
from semestral.planner.search.space import SearchSpace
from semestral.planner.search.problem import SearchProblem
from semestral.planner.search.rrt import RRT, SearchNode


def state(s=0., phi=0., u=0., v=0.):
    return SearchState(s=s, phi=phi, u=u, v=v)


class StraightPath:
    total_length = 0.1

    def get_pose(self, s):
        return SE3(translation=[0., 0., s])


class TiltedPath(StraightPath):
    def get_pose(self, s):
        return SE3([0., 0., s], SO3.ry(0.7))


class StaticModel:
    def __init__(self, transform=None):
        self.transform = transform if transform is not None else SE3()
        self.times = []

    def predict(self, t):
        self.times.append(t)
        return self.transform


class FakeRobot:
    """Trivial reversible 6D kinematics; q[4] distinguishes fake IK branches."""
    def in_limits(self, q):
        return q.shape == (6,) and np.all(np.isfinite(q)) and np.all(np.abs(q) <= 4.)

    def get_hoop_pose(self, q):
        return SE3(q[:3], SO3.rz(q[3]))

    def get_ik_candidates(self, pose):
        r = pose.rotation.rot
        q = np.r_[pose.translation, np.arctan2(r[1, 0], r[0, 0]), 0., 0.]
        return [q]


def problem_fixture():
    return SearchProblem(SearchSpace(StraightPath(), .01), FakeRobot(), StaticModel(), 10., .02)


class TestSearchSpace(unittest.TestCase):
    def setUp(self):
        self.space = SearchSpace(StraightPath(), .01)

    def test_bounds(self):
        for x in [state(), state(.1), state(.05, np.pi - 1e-9, .006, .007)]:
            self.assertTrue(self.space.in_bounds(x))
        for x in [state(-.001), state(.101), state(phi=np.pi+.001),
                  state(u=.011), state(u=.008, v=.008)]:
            self.assertFalse(self.space.in_bounds(x))

    def test_nonfinite_states(self):
        for key in ('s', 'phi', 'u', 'v'):
            for value in (np.nan, np.inf, -np.inf):
                kwargs = dict(s=.05, phi=0., u=0., v=0.)
                kwargs[key] = value
                with self.subTest(key=key, value=value):
                    self.assertFalse(self.space.in_bounds(state(**kwargs)))

    def test_pose_uses_local_columns_and_local_roll(self):
        space = SearchSpace(TiltedPath(), .01)
        x = state(.04, .5, .003, -.004)
        nominal = space.path.get_pose(x.s)
        pose = space.get_pose(x)
        R = nominal.rotation.rot
        np.testing.assert_allclose(pose.translation,
            nominal.translation + R[:, 0]*x.u + R[:, 1]*x.v)
        np.testing.assert_allclose(pose.rotation.rot, R @ SO3.rz(x.phi).rot)
        np.testing.assert_allclose(pose.rotation.rot[:, 2], R[:, 2])

    def test_sample_within_bounds_and_uniform_disk(self):
        rng_state = np.random.get_state()
        try:
            np.random.seed(123)
            samples = [self.space.sample() for _ in range(3000)]
        finally:
            np.random.set_state(rng_state)
        self.assertTrue(all(self.space.in_bounds(x) for x in samples))
        # Uniform disk: E[r^2]/R^2 = 1/2, not 1/3 (uniform radius).
        self.assertAlmostEqual(np.mean([(x.u*x.u+x.v*x.v)/.01**2 for x in samples]), .5, delta=.04)

    def test_zero_clearance(self):
        space = SearchSpace(StraightPath(), 0.)
        x = space.sample()
        self.assertEqual((x.u, x.v), (0., 0.))
        self.assertTrue(space.in_bounds(x))

    def test_periodic_distance_and_interpolation(self):
        a, b = state(.02, np.deg2rad(179)), state(.08, np.deg2rad(-179))
        mid = self.space.interpolate(a, b, .5)
        self.assertAlmostEqual(mid.s, .05)
        self.assertAlmostEqual(abs(mid.phi), np.pi)
        self.assertAlmostEqual(self.space.distance(a, mid),
                               self.space.distance(a, b)/2)
        self.assertAlmostEqual(self.space.distance(a, b), self.space.distance(b, a))
        self.assertAlmostEqual(self.space.distance(a, a), 0.)
        self.assertAlmostEqual(self.space.distance(state(phi=np.pi), state(phi=-np.pi)), 0.)

    def test_interpolate_offsets_and_endpoints(self):
        a, b = state(.02, .1, .003, -.004), state(.08, .3, -.003, .004)
        mid = self.space.interpolate(a, b, .5)
        np.testing.assert_allclose([mid.s, mid.phi, mid.u, mid.v], [.05,.2,0.,0.])
        for t, expected in [(0., a), (1., b)]:
            self.assertAlmostEqual(self.space.distance(self.space.interpolate(a,b,t), expected), 0.)


class TestSearchProblem(unittest.TestCase):
    def setUp(self):
        self.problem = problem_fixture()

    def test_pose_uses_prediction_time_and_composition(self):
        self.problem.motion_model = StaticModel(SE3([.4,.2,.1], SO3.rz(.7)))
        x = state(.04, .3, .003, .004)
        expected = self.problem.motion_model.transform * self.problem.space.get_pose(x)
        actual = self.problem.get_pose(x)
        np.testing.assert_allclose(actual.homogeneous(), expected.homogeneous())
        self.assertAlmostEqual(self.problem.motion_model.times[-1], 12.)

    def test_out_of_bounds_does_not_call_ik(self):
        with patch.object(self.problem.robot, 'get_ik_candidates') as ik:
            self.assertEqual(self.problem.get_candidates(state(-.001)), [])
            ik.assert_not_called()

    def test_validate_configuration(self):
        x = state(.04, .2, .002)
        q = self.problem.get_candidates(x)[0]
        self.assertTrue(self.problem.validate_configuration(x,q))
        for k, shift in [(0,.01),(3,.1),(4,10.)]:
            wrong = q.copy()
            wrong[k] += shift
            self.assertFalse(self.problem.validate_configuration(x,wrong))
        wrong = q.copy()
        wrong[0] = np.nan
        self.assertFalse(self.problem.validate_configuration(x,wrong))

    def test_connect_checks_all_samples_and_keeps_best_branch(self):
        a, b = state(), state(.006)
        q = self.problem.get_candidates(a)[0]
        def branches(pose):
            good = FakeRobot().get_ik_candidates(pose)[0]
            other = good.copy()
            other[4] = 2.
            return [good, other]  # Last candidate is invalid transition.
        with patch.object(self.problem.robot,'get_ik_candidates',side_effect=branches):
            edge = self.problem.connect(a,b,q,resolution=.002)
        self.assertIsNotNone(edge)
        self.assertEqual(len(edge),4)
        np.testing.assert_allclose(np.asarray(edge)[:,2],[0.,.002,.004,.006])
        np.testing.assert_allclose(np.asarray(edge)[:,4],0.)

    def test_unreachable_intermediate_rejected(self):
        def blocked(pose):
            return [] if .0029 <= pose.translation[2] <= .0031 else FakeRobot().get_ik_candidates(pose)
        with patch.object(self.problem.robot,'get_ik_candidates',side_effect=blocked):
            self.assertIsNone(self.problem.connect(state(),state(.006),np.zeros(6),resolution=.003))

    def test_jump_rejected(self):
        def other_branch(pose):
            q = FakeRobot().get_ik_candidates(pose)[0]
            q[4] = 2.
            return [q]
        with patch.object(self.problem.robot,'get_ik_candidates',side_effect=other_branch):
            self.assertIsNone(self.problem.connect(state(),state(.006),np.zeros(6)))

    def test_backward_and_zero_progress_rejected(self):
        q = self.problem.get_candidates(state(.04))[0]
        for target in [state(.03),state(.04,.1)]:
            self.assertIsNone(self.problem.connect(state(.04),target,q))


class TestRRT(unittest.TestCase):
    def setUp(self):
        self.problem = problem_fixture()
        self.rrt = RRT(self.problem,step_size=.025,max_iterations=20,goal_bias=1.)

    def test_nearest_excludes_future(self):
        self.rrt.nodes = [SearchNode(state(.01),np.zeros(6),None,[]),
                          SearchNode(state(.051),np.zeros(6),0,[])]
        self.assertEqual(self.rrt.nearest(state(.05)),0)
        self.assertIsNone(self.rrt.nearest(state(.005)))

    def test_steer_limits_distance(self):
        a,b = state(),state(.09,.2)
        x = self.rrt.steer(a,b)
        self.assertAlmostEqual(self.problem.space.distance(a,x),self.rrt.step_size)
        self.assertEqual(self.rrt.steer(a,a),a)

    def test_failed_expand_leaves_tree_unchanged(self):
        self.rrt.nodes = [SearchNode(state(),np.zeros(6),None,[])]
        with patch.object(self.problem,'connect',return_value=None):
            self.assertIsNone(self.rrt.expand(state(.05)))
        self.assertEqual(len(self.rrt.nodes),1)

    def test_complete_plan_and_reconstruction(self):
        with patch.object(self.problem.space,'sample',return_value=state(.05)):
            path = self.rrt.plan(state(),np.zeros(6))
        self.assertIsNotNone(path)
        self.assertAlmostEqual(path[0][0].s,0.)
        self.assertAlmostEqual(path[-1][0].s,.1)
        self.assertGreater(len(path),len(self.rrt.nodes))
        self.assertTrue(np.all(np.diff([x.s for x,q in path])>0.))
        self.assertTrue(np.all(np.abs(np.diff([q for x,q in path],axis=0))<=.1+1e-12))
        for x,q in path:
            self.assertTrue(self.problem.validate_configuration(x,q))

    def test_detour_around_blocked_center(self):
        # A strip forbidden near its center; synthetic IK obstacle, not collision model.
        def obstacle(pose):
            p = pose.translation
            if .033 <= p[2] <= .067 and abs(p[0]) < .004:
                return []
            return FakeRobot().get_ik_candidates(pose)
        targets = [state(.025, u=.008), state(.05,u=.008),
                   state(.075,u=.008), state(.1)]
        planner = RRT(self.problem,step_size=.03,max_iterations=4,goal_bias=0.)
        with patch.object(self.problem.robot,'get_ik_candidates',side_effect=obstacle), \
             patch.object(self.problem.space,'sample',side_effect=targets):
            self.assertIsNone(self.problem.connect(state(),state(.1),np.zeros(6)))
            path = planner.plan(state(),np.zeros(6))
        self.assertIsNotNone(path)
        self.assertAlmostEqual(path[-1][0].s,.1)
        self.assertTrue(all(abs(x.u)>=.004 for x,q in path if .033 <= x.s <= .067))

    def test_no_solution_and_reset(self):
        with patch.object(self.problem,'connect',return_value=None), \
             patch.object(self.problem.space,'sample',return_value=state(.05)):
            self.assertIsNone(self.rrt.plan(state(),np.zeros(6)))
        self.assertEqual(len(self.rrt.nodes),1)
        self.assertIsNone(self.rrt.plan(state(-.1),np.zeros(6)))
        self.assertEqual(len(self.rrt.nodes),0)

    def test_start_already_at_goal(self):
        x = state(.1)
        path = self.rrt.plan(x,self.problem.get_candidates(x)[0])
        self.assertEqual(len(path),1)
        self.assertEqual(path[0][0],x)


if __name__ == '__main__':
    unittest.main()
