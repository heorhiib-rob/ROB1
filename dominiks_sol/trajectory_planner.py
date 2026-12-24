
import numpy as np

from so3 import SO3
from se3 import SE3

from motion_model import predict_maze_transform
from calibrate_robot import estimate_move_duration

T_FLANGE_HOOP = SE3(
    translation=np.array([-0.135, 0.0, 0.0])
).homogeneous()

T_HOOP_FLANGE = np.linalg.inv(T_FLANGE_HOOP)

R_HOOP_WORKING = np.array([
    [ 0, -1,  0],
    [-1,  0,  0],
    [ 0,  0, -1],
])

def _rotation_z(angle):
    """Rotace kolem lokální osy Z."""
    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def find_ik_solution(
    robot,
    T_robot_hoop,
    q_previous,
    angle_range=15,
    angle_step=5,
):
    q_previous = np.asarray(q_previous, dtype=float)

    T = T_robot_hoop.homogeneous().copy()
    T[:3, :3] = R_HOOP_WORKING

    best_q = None
    best_distance = float("inf")

    angles = np.arange(
        -angle_range,
        angle_range + angle_step,
        angle_step,
    )

    for angle_deg in angles:
        angle = np.deg2rad(angle_deg)

        T_candidate = T.copy()
        T_candidate[:3, :3] = (
            R_HOOP_WORKING @ _rotation_z(angle)
        )

        # Požadovaná transformace středu obruče.
        # Přepočet na požadovanou transformaci příruby.
        T_target_flange = (
            T_candidate @ T_HOOP_FLANGE
        )

        solutions = robot.ik(T_target_flange)

        if solutions is None:
            continue

        solutions = np.asarray(solutions, dtype=float)

        if solutions.ndim == 1:
            solutions = solutions.reshape(1, -1)

        for q in solutions:
            if q.shape != q_previous.shape:
                continue

            if not robot.in_limits(q):
                continue

            distance = np.linalg.norm(q - q_previous)

            if distance < best_distance:
                best_distance = distance
                best_q = q.copy()

    return best_q


def plan_trajectory(
    robot,
    checkpoints,
    motion_model,
    speed_model,
    start_time,
    max_iterations=20,
    tolerance=0.005,
):
    """
    Naplánuje průjezd trajektorií.

    start_time:
        Absolutní čas perf_counter(), kdy robot začne opouštět
        čekací pozici.

    Returns:
        dict | None
    """
    if not checkpoints:
        return None

    q_previous = np.asarray(robot.get_q(), dtype=float).copy()

    n = len(checkpoints)

    # Počáteční odhad časů dosažení checkpointů.
    arrival_times = np.full(n, start_time + 0.5)

    for iteration in range(max_iterations):
        waypoints = []
        new_arrival_times = np.zeros(n)

        q_prev = q_previous.copy()
        previous_time = start_time

        for i, checkpoint in enumerate(checkpoints):

            # Odhad času dosažení aktuálního checkpointu.
            timestamp = arrival_times[i]

            # Predikce polohy bludiště v daném čase.
            T_robot_maze_matrix = predict_maze_transform(
                motion_model,
                timestamp,
            )

            T_robot_maze = SE3(
                T_robot_maze_matrix[:3, 3],
                SO3(T_robot_maze_matrix[:3, :3]),
            )

            # Převod checkpointu z maze do robot souřadnic.
            T_robot_hoop_matrix = (
                T_robot_maze.homogeneous()
                @ checkpoint["pose"].homogeneous()
            )

            T_robot_hoop = SE3(
                T_robot_hoop_matrix[:3, 3],
                SO3(T_robot_hoop_matrix[:3, :3]),
            )

            # IK.
            q = find_ik_solution(
                robot,
                T_robot_hoop,
                q_prev,
            )

            if q is None:
                print(f"IK failed at checkpoint {i}")
                return None

            # Odhad doby pohybu.
            duration = estimate_move_duration(
                speed_model,
                q_prev,
                q,
            )

            arrival_time = previous_time + duration

            new_arrival_times[i] = arrival_time

            waypoints.append({
                "timestamp": float(arrival_time),
                "q": q.copy(),
                "distance": float(checkpoint["distance"]),
                "duration": float(duration),
            })

            q_prev = q
            previous_time = arrival_time

        # Kontrola konvergence časování.
        error = np.max(
            np.abs(new_arrival_times - arrival_times)
        )

        print(
            f"Iteration {iteration + 1}: "
            f"time error = {error:.4f} s"
        )

        if error < tolerance:
            return {
                "start_time": float(start_time),
                "waypoints": waypoints,
                "total_duration": float(
                    waypoints[-1]["timestamp"] - start_time
                ),
            }

        arrival_times = new_arrival_times

    print("Planning did not converge.")
    return None


def find_feasible_plan(
    robot,
    checkpoints,
    motion_model,
    speed_model,
    start_times,
):
    """
    Zkouší různé časy zahájení průjezdu.

    Returns:
        plan | None
    """
    for start_time in start_times:
        print(f"\nTrying start time: {start_time:.3f}")

        plan = plan_trajectory(
            robot,
            checkpoints,
            motion_model,
            speed_model,
            start_time,
        )

        if plan is not None:
            print("Feasible plan found.")
            return plan

    print("No feasible plan found.")
    return None
