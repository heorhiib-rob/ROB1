from .space import SearchSpace
from .state import SearchState

import numpy as np

class SearchPath:
    def __init__(
            self,
            space : SearchSpace,
            path : list[tuple[SearchState, np.ndarray]]
    ):
        self.space = space
        self.trajectory = path

        self.progresses = np.array([
            state.s for state, _ in path
        ])
        if np.any(np.diff(self.progresses) <= 0):
            raise ValueError("Path progress must be strictly increasing")

    def _find_segment(self, s: float) -> tuple[int, float]:
        if not np.isfinite(s):
            raise ValueError("Progress must be finite number")
        if s <= self.progresses[0]:
            return 0,0

        if s >= self.progresses[-1]:
            return len(self.progresses) - 2, 1.0

        idx = int(np.searchsorted(self.progresses, s))

        start = self.trajectory[idx - 1][0]
        end = self.trajectory[idx][0]

        alpha = (s - start.s) / (end.s - start.s)

        return idx - 1, float(alpha)
        

    def get_state(self, s : float) -> SearchState:
        idx, alpha = self._find_segment(s)

        return self.space.interpolate(
            self.trajectory[idx][0],
            self.trajectory[idx+1][0], 
            alpha
            )

    def get_q_ref(self, s : float) -> np.ndarray:
        idx, alpha = self._find_segment(s)

        return (
            self.trajectory[idx][1] + 
            alpha * 
            (self.trajectory[idx+1][1] -
             self.trajectory[idx][1])
        )