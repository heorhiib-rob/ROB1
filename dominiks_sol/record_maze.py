import time
import numpy as np

def record_maze_motion(camera, duration=10.0):
    """
    Zaznamenává pohyb bludiště po zadanou dobu.
    Ukládá pouze snímky, ve kterých jsou detekovány oba markery.

    Returns:
        dict:
            timestamps: (N,) absolutní časy z perf_counter()
            transforms: (N, 4, 4) transformace T_robot_maze
    """
    timestamps = []
    transforms = []

    start = time.perf_counter()
    deadline = start + duration

    while time.perf_counter() < deadline:
        img = camera.get_img()
        timestamp = time.perf_counter()

        T = camera.get_maze_transformation(img)

        if T is None:
            continue

        timestamps.append(timestamp)
        transforms.append(T.homogeneous())

    if len(transforms) < 3:
        raise RuntimeError(
            f"Nedostatek validních měření: {len(transforms)}."
        )

    return {
        "timestamps": np.asarray(timestamps),
        "transforms": np.asarray(transforms),
        "start_time": start,
        "end_time": time.perf_counter(),
    }