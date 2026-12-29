from .problem import SearchProblem
from .state import SearchState
import numpy as np

class PathSmoother:
    def __init__(
            self,
            problem : SearchProblem,
            max_iterations : int = 200
    ) -> None:
        self.problem = problem
        self.max_iterations = max_iterations


    def shortcut(
            self,
            path : list[tuple[SearchState, np.ndarray]],
            i : int,
            j : int
    ) -> list[tuple[SearchState, np.ndarray]] | None:
        if not 0 <= i < j < len(path):
            raise ValueError("Invalid shortcut indices")

        if j - i < 2:
            return None
        
        start, q_start = path[i]
        end, q_end = path[j]

        edge = self.problem.connect(
            start=start,
            end=end,
            q_start=q_start
        )

        if edge is None:
            return None

        if not np.allclose(edge[-1], q_end, atol=1e-4, rtol=0.0):
            return None

        n_steps = len(edge) - 1

        path_section : list[tuple[SearchState, np.ndarray]] = []
        for k, cfg in enumerate(edge):
            alpha = k / n_steps

            state = self.problem.space.interpolate(
                start,
                end,
                alpha
            )

            path_section.append((state, cfg))

        new_path = path[:i] + path_section + path[j+1:]

        return new_path

    def cost(
            self,
            path : list[tuple[SearchState, np.ndarray]]
    ) -> float:
        if len(path) < 2:
            return 0.0

        s = np.array([state.s for state, _ in path])
        phi = np.array([state.phi for state, _ in path])
        u = np.array([state.u for state, _ in path])
        v = np.array([state.v for state, _ in path])
        q = np.array([cfg for _, cfg in path])

        roll_cost = np.sum(np.abs(np.diff(phi)))

        length = s[-1] - s[0]
        orientation_cost = np.trapezoid(
            np.abs(phi), s
        ) / length

        radius = np.hypot(u, v)
        clearance_cost = np.trapezoid(
            radius, s
        ) / length

        joint_cost = np.sum(
            np.linalg.norm(np.diff(q, axis=0), axis=1)
        )

        return float(
            1.0 * roll_cost
            + 1.0 * orientation_cost
            + 1.0 * clearance_cost / 0.01
            + 0.5 * joint_cost
        )

    def smooth(
            self,
            path : list[tuple[SearchState, np.ndarray]]
    ) -> list[tuple[SearchState, np.ndarray]]:

        if len(path) < 3:
            return path

        best_path = path.copy()
        best_cost = self.cost(path)

        for _ in range(self.max_iterations):

            i, j = sorted(
                np.random.choice(
                    len(best_path),
                    size = 2,
                    replace=False   
                )
            )

            if j - i < 2:
                continue

            candidate = self.shortcut(best_path, i, j)

            if candidate is None:
                continue

            candidate_cost = self.cost(candidate)

            if candidate_cost < best_cost - 1e-9:
                best_path = candidate
                best_cost = candidate_cost 

        return best_path