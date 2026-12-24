
import numpy as np
from se3 import SE3
from so3 import SO3

def generate_checkpoints(planner, step=0.005, z_offset=0.011):
    """
    Vygeneruje checkpointy podél geometrické trajektorie.

    Args:
        planner: Planner instance.
        step: Vzdálenost mezi checkpointy [m].
        z_offset: O kolik snížit výšku checkpointů [m].

    Returns:
        list[dict]:
            distance: Vzdálenost od začátku trajektorie [m].
            pose: SE3 póza v souřadnicích bludiště.
    """
    if step <= 0:
        raise ValueError("Step must be positive.")

    total_length = planner.length()
    distances = np.arange(0.0, total_length, step)

    if len(distances) == 0 or not np.isclose(
        distances[-1], total_length
    ):
        distances = np.append(distances, total_length)

    checkpoints = []

    for s in distances:
        pose = planner.get_pose(float(s))
        T = pose.homogeneous().copy()

        # Snížení výšky o 0,5 cm.
        T[2, 3] -= z_offset

        checkpoints.append({
            "distance": float(s),
            "pose": SE3(
                translation=T[:3, 3],
                rotation=SO3(T[:3, :3]),
            ),
        })

    return checkpoints