from dataclasses import dataclass, replace
import numpy as np
import time

from .state import SearchState
from .problem import SearchProblem
from .smoother import PathSmoother

@dataclass
class SearchNode:
    state : SearchState
    q : np.ndarray
    parent : int | None
    edge : list[np.ndarray]

class RRT:
    def __init__(
            self,
            problem : SearchProblem,
            step_size : float = 0.08,
            max_iterations : int = 5000,
            goal_bias : float = 0.1,
            max_time : float = 2.0
    ) -> None:
        self.problem = problem

        if not np.isfinite(step_size) or step_size <= 0.0:
            raise ValueError("Step size must be finite positive number")
        self.step_size = step_size

        if not np.isfinite(max_time) or max_time <= 0.0:
            raise ValueError("Max time should be positive finite number")
        self.max_time = max_time

        if not isinstance(max_iterations, int) or max_iterations <= 0:
            raise ValueError("Max iterations must be a positive integer")
        self.max_iterations = max_iterations

        if not np.isfinite(goal_bias) or not 0.0 <= goal_bias <= 1.0:
            raise ValueError("Goal bias must be between 0 and 1")
        self.goal_bias = goal_bias

        self.nodes : list[SearchNode] = []
        self.smoother = PathSmoother(problem)

        self.raw_path: list[tuple[SearchState, np.ndarray]] = []

    def nearest(self, state : SearchState) -> int | None:
        if not self.problem.space.in_bounds(state):
            return None

        best_idx = None
        best_dist = float("inf")

        for i, node in enumerate(self.nodes):
            if node.state.s >= state.s:
                continue

            dist = self.problem.space.distance(node.state, state)

            if dist < best_dist:
                best_dist = dist
                best_idx = i

        return best_idx

    def steer(
            self,
            start  : SearchState,
            target : SearchState
    ) -> SearchState:
        dist = self.problem.space.distance(start, target)
        if dist <= self.step_size:
            return target

        alpha = self.step_size / dist
        return self.problem.space.interpolate(start, target, alpha)

    def expand(
            self,
            target : SearchState
    ) -> int | None:
        near_idx = self.nearest(target)

        if near_idx is None:
            return None

        near_node = self.nodes[near_idx]

        new_state = self.steer(
            near_node.state,
            target
        )

        edge = self.problem.connect(
            start = near_node.state,
            end = new_state,
            q_start = near_node.q
        )

        if edge is None:
            return None

        new_node = SearchNode(
            new_state,
            edge[-1],
            near_idx,
            edge
        )

        self.nodes.append(new_node)
        return len(self.nodes) - 1

    def _reconstruct_indices(
            self,
            goal_idx : int
    ) -> list[int]:
        indices = []
        idx : int | None = goal_idx
        while not idx is None:
            indices.append(idx)
            idx = self.nodes[idx].parent

        indices.reverse()
        return indices

    def reconstruct_path(
            self,
            goal_idx : int
    ) -> list[tuple[SearchState, np.ndarray]]:

        indices = self._reconstruct_indices(goal_idx)

        root = self.nodes[indices[0]]
        path = [(root.state, root.q)]

        for parent_idx, child_idx in zip(indices, indices[1:]):
            parent = self.nodes[parent_idx]
            child = self.nodes[child_idx]

            edge = child.edge
            if len(edge) < 2:
                raise RuntimeError("Invalid edge")

            for i in range(1, len(edge)):
                alpha = i/(len(edge) - 1)

                between_state = self.problem.space.interpolate(
                    parent.state,
                    child.state,
                    alpha
                )
                path.append((between_state, edge[i]))

        return path

    def plan(
            self,
            start : SearchState,
            q_start : np.ndarray
    ) -> list[tuple[SearchState, np.ndarray]] | None:

        self.nodes.clear()
        self.raw_path.clear()
        if not self.problem.validate_configuration(
            start,
            q_start
        ):
            return None

        self.nodes.append(
            SearchNode(
                state = start,
                q = q_start.copy(),
                parent = None,
                edge = []
            )
        )

        length = self.problem.space.path.total_length
        if start.s >= length - 1e-9:
            return self.reconstruct_path(0)

        start_t = time.perf_counter()

        for _ in range(self.max_iterations):

            if (
                self.max_time is not None and
                time.perf_counter() - start_t >= self.max_time
            ):
                return None
            target = self.problem.space.sample()

            if np.random.random() < self.goal_bias:
                target = replace(target, s=length)

            new_idx = self.expand(target)
            if new_idx is None:
                continue

            node = self.nodes[new_idx]
            if node.state.s >= length - 0.02:
                self.raw_path = self.reconstruct_path(new_idx)
                #return self.smoother.smooth(self.raw_path)
                return self.raw_path

        return None
            