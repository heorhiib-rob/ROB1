
import json
import time
from pathlib import Path

import numpy as np
from ctu_crs import CRS97


OUTPUT_FILE = Path(__file__).parent / "robot_speed_model.json"

SPEED = 0.8
ACCELERATION = 0.8

# Pozor: stejné jednotky jako robot.get_q().
TEST_DELTAS = [0.05, 0.1, 0.15, 0.3, 0.5, 1]


def measure_move(robot, q_target):
    start = time.perf_counter()

    robot.move_to_q(q_target)
    robot.wait_for_motion_stop()

    return time.perf_counter() - start


def calibrate_robot(robot, test_deltas, joint_indices=None):
    q_reference = np.asarray(robot.get_q(), dtype=float).copy()
    n_joints = len(q_reference)

    if joint_indices is None:
        joint_indices = range(n_joints)

    measurements = {str(i): [] for i in joint_indices}

    for joint in joint_indices:
        print(f"\n=== CALIBRATING JOINT {joint} ===")

        for delta in test_deltas:
            for direction in (-1, 1):
                q_target = q_reference.copy()
                q_target[joint] += direction * delta

                if not robot.in_limits(q_target):
                    print(f"Skipping {direction * delta:+.4f}: outside limits")
                    continue

                try:
                    duration = measure_move(robot, q_target)

                    measurements[str(joint)].append({
                        "delta": float(delta),
                        "direction": int(direction),
                        "duration": float(duration),
                    })

                    print(
                        f"Delta: {direction * delta:+.4f} | "
                        f"Duration: {duration:.3f} s"
                    )

                finally:
                    robot.move_to_q(q_reference)
                    robot.wait_for_motion_stop()

    return {
        "q_reference": q_reference.tolist(),
        "measurements": measurements,
    }


def fit_robot_speed_model(calibration_data):
    model = {}

    for joint, samples in calibration_data["measurements"].items():
        if len(samples) < 2:
            raise ValueError(f"Not enough measurements for joint {joint}")

        distances = np.array([s["delta"] for s in samples])
        durations = np.array([s["duration"] for s in samples])

        A = np.column_stack((np.ones_like(distances), distances))
        a, b = np.linalg.lstsq(A, durations, rcond=None)[0]

        model[joint] = {
            "a": float(max(0.0, a)),
            "b": float(max(0.0, b)),
        }

    return {"joints": model}


def estimate_move_duration(speed_model, q_start, q_end):
    q_start = np.asarray(q_start, dtype=float)
    q_end = np.asarray(q_end, dtype=float)

    if q_start.shape != q_end.shape:
        raise ValueError("q_start and q_end must have the same shape")

    durations = []

    for joint, params in speed_model["joints"].items():
        delta = abs(q_end[int(joint)] - q_start[int(joint)])
        duration = params["a"] + params["b"] * delta
        durations.append(duration)

    return max(durations, default=0.0)


def save_calibration(calibration_data, speed_model, filename):
    output = {
        "speed": SPEED,
        "acceleration": ACCELERATION,
        "calibration": calibration_data,
        "model": speed_model,
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print(f"\nCalibration saved to: {filename}")


def load_speed_model(filename=OUTPUT_FILE):
    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["model"]


def main():
    robot = CRS97()

    try:
        robot.initialize(home=False)
        robot.soft_home()

        #robot.set_speed_relative(SPEED)
        #robot.set_acceleration_relative(ACCELERATION)

        input(
            "\nPrepare a clear workspace and press ENTER "
            "to start calibration..."
        )

        calibration_data = calibrate_robot(
            robot,
            test_deltas=TEST_DELTAS,
        )

        speed_model = fit_robot_speed_model(calibration_data)

        save_calibration(
            calibration_data,
            speed_model,
            OUTPUT_FILE,
        )

        print("\n=== CALIBRATION MODEL ===")
        for joint, params in speed_model["joints"].items():
            print(
                f"Joint {joint}: "
                f"a={params['a']:.4f}, "
                f"b={params['b']:.4f}"
            )

    finally:
        robot.close()


if __name__ == "__main__":
    main()
