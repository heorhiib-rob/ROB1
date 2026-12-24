import numpy as np


def fit_maze_motion(recording):
    """
    Odhadne konstantní úhlovou rychlost a střed otáčení bludiště.

    Args:
        recording: Výstup record_maze_motion().

    Returns:
        dict:
            t0: počáteční čas
            theta0: počáteční úhel
            omega: úhlová rychlost [rad/s]
            center: střed otáčení [x, y]
            offset: počáteční offset od středu [x, y]
            z: průměrná výška bludiště
            residual: RMS chyba fitu polohy [m]
    """
    timestamps = recording["timestamps"]
    transforms = recording["transforms"]

    if len(timestamps) < 3:
        raise ValueError("Pro fit jsou potřeba alespoň 3 měření.")

    t0 = timestamps[0]
    t = timestamps - t0

    positions = transforms[:, :3, 3]
    rotations = transforms[:, :3, :3]

    # Úhel natočení kolem osy Z.
    angles = np.unwrap(
        np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    )

    # Lineární fit theta(t) = theta0 + omega * t.
    A = np.column_stack((np.ones_like(t), t))
    theta0, omega = np.linalg.lstsq(A, angles, rcond=None)[0]

    # Fit x/y polohy:
    # x = cx + cos(theta)*ox - sin(theta)*oy
    # y = cy + sin(theta)*ox + cos(theta)*oy
    cos_theta = np.cos(angles)
    sin_theta = np.sin(angles)

    A_xy = np.zeros((2 * len(t), 4))

    A_xy[0::2, 0] = 1.0
    A_xy[1::2, 1] = 1.0

    A_xy[0::2, 2] = cos_theta
    A_xy[0::2, 3] = -sin_theta

    A_xy[1::2, 2] = sin_theta
    A_xy[1::2, 3] = cos_theta

    b_xy = positions[:, :2].reshape(-1)

    params = np.linalg.lstsq(A_xy, b_xy, rcond=None)[0]

    center = params[:2]
    offset = params[2:]

    predicted_xy = (
        center
        + np.column_stack((
            cos_theta * offset[0] - sin_theta * offset[1],
            sin_theta * offset[0] + cos_theta * offset[1],
        ))
    )

    residual = np.sqrt(
        np.mean(np.sum((positions[:, :2] - predicted_xy) ** 2, axis=1))
    )

    return {
        "t0": float(t0),
        "theta0": float(theta0),
        "omega": float(omega),
        "center": center,
        "offset": offset,
        "z": float(np.mean(positions[:, 2])),
        "residual": float(residual),
    }


def predict_maze_transform(model, timestamp):
    """
    Predikuje transformaci bludiště v absolutním čase perf_counter().

    Returns:
        np.ndarray: Transformace T_robot_maze, shape (4, 4).
    """
    dt = timestamp - model["t0"]
    theta = model["theta0"] + model["omega"] * dt

    c = np.cos(theta)
    s = np.sin(theta)

    R = np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])

    position_xy = model["center"] + R[:2, :2] @ model["offset"]

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [
        position_xy[0],
        position_xy[1],
        model["z"],
    ]

    return T