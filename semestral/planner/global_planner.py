import numpy as np

from semestral.planner.trajectory import Trajectory, Line
from semestral.planner.path import Path
from robotics_toolbox.core.se3 import SE3
from semestral.planner.search.search_path import SearchPath
from semestral.planner.search.state import SearchState

class GlobalPlanner:
    def __init__(
            self, 
            segmets : list[Trajectory],
            entry_distance : float = 0.04, # Distance from approach pose to mazes start
            round_trip : bool = True
        ) -> None:

        if not segmets:
            raise ValueError("Empty trajectory")

        if not np.isfinite(entry_distance) or entry_distance < 0:
            raise ValueError("Invalid entry distance")

        tr = [s.reverse() for s in reversed(segmets)]

        # entry passage
        if entry_distance > 0.0:
            p_start = tr[0].get_position(0.0)
            tangent = tr[0].get_tangent(0.0)


            entry = Line.from_t(
                p_start - entry_distance * tangent,
                p_start
            )

            tr.insert(0, entry)
        
        if round_trip:
            tr += [s.reverse() for s in reversed(tr)]

        self.path = Path(tr, round_trip)

        self.search_path : SearchPath | None = None

        self.progress = 0.0

        self.search_back = .02
        self.search_forward = .05
        self.endpoint_tol = .01

    def set_search_path(self, search_path : SearchPath) -> None:
        self.search_path = search_path

    def get_state(self, s:float) -> SearchState:
        if self.search_path is None:
            raise RuntimeError("Search path is not initialized")

        return self.search_path.get_state(s)

    def get_q_ref(self, s: float) -> np.ndarray:
        if self.search_path is None:
            raise RuntimeError("Search path is not initialized")

        return self.search_path.get_q_ref(s)

    def update_progress(self, hoop_pose_maze : SE3) -> None:
        """
        Updates current progress

        params : 
        hoop_pose_maze : hoop pose in maze coords
        """

        s_min = self.progress - self.search_back
        s_max = self.progress + self.search_forward

        new_p = self.path.inverse(hoop_pose_maze, s_min, s_max)
        self.progress = new_p

    def get_remaining_length(self) -> float:
        return self.path.total_length - self.progress

    def get_next_boundary(self) -> float:
        idx = np.searchsorted(
            self.path.cumulative_lengths,
            self.progress,
            side="right")
        idx = min(idx, len(self.path.cumulative_lengths) - 1) 
        return self.path.cumulative_lengths[idx]

    def is_finished(self) -> bool:
        return self.get_remaining_length() <= self.endpoint_tol

    def reset(self) -> None:
        self.progress = 0.0
        self.search_path = None

    def get_checkpoints(
            self,
            step : float = 0.01
    ) -> list[SearchState]:

        if not np.isfinite(step) or step <= 0:
            raise ValueError("Invalid checkpoint step")

        checkpoints = [self.get_state(0.0)]

        for start, end in zip(
            self.path.cumulative_lengths[:-1],
            self.path.cumulative_lengths[1:]
        ):
            length = end - start
            n = max(1, int(np.ceil(length/step)))

            for s in np.linspace(start, end, n + 1)[1:]:
                checkpoints.append(self.get_state(s))

        return checkpoints