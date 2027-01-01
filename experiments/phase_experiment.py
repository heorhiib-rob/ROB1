"""Offline phase sweep for ROB1. No robot motion or camera access.

Examples (from the repository root):
    uv run python -m experiments.phase_experiment B
    uv run python -m experiments.phase_experiment ALL --phase-step 30
    uv run python -m experiments.phase_experiment B --phases 0 30 330 --render
"""

import argparse
import csv
import inspect
import json
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from ctu_crs import CRS97
from semestral.control.robot import Robot
from semestral.control.executor import Executor
from semestral.control.robot_motion_model import RobotMotionModel
from semestral.perception import MotionModel
from semestral.planner.global_planner import GlobalPlanner
from semestral.planner.mazes import TRAJECTORIES


# Measured maze motion parameters (metres, radians, seconds).
CENTER = np.array([0.48167059, 0.41324833])
OFFSET = np.array([0.02350045, -0.13702107])
Z = 0.08
OMEGA = -0.22
START_TIME = 0.0
CHECKPOINT_STEP = 0.01


def make_executor(robot, robot_motion_model, maze, motion_model):
    global_planner = GlobalPlanner(TRAJECTORIES[maze])

    kwargs = dict(
        robot=robot,
        global_planner=global_planner,
        motion_model=motion_model,
        robot_motion_model=robot_motion_model,
        camera=Mock(),
    )

    # Compatible with the old Executor and the version without LocalPlanner.
    if "local_planner" in inspect.signature(Executor.__init__).parameters:
        from semestral.planner.local_planner import LocalPlanner
        kwargs["local_planner"] = LocalPlanner(global_planner, motion_model)

    return Executor(**kwargs), global_planner


def audit_trajectory(robot, path, motion_model, trajectory, sample_dt):
    """Dense FK check under linear joint interpolation (not collision detection)."""
    if len(trajectory) < 2 or not np.isclose(trajectory[0][0], 0.0):
        raise ValueError("Invalid trajectory: expected initial q and at least one move")

    ts = np.array([t for t, _ in trajectory], dtype=float)
    if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0.0):
        raise ValueError("Invalid trajectory timestamps")

    max_error = 0.0
    start_error = 0.0
    end_error = 0.0

    for i, ((t0, q0), (t1, q1)) in enumerate(zip(trajectory, trajectory[1:])):
        q0 = np.asarray(q0, dtype=float)
        q1 = np.asarray(q1, dtype=float)
        if q0.shape != q1.shape or not np.all(np.isfinite([q0, q1])):
            raise ValueError("Invalid joint configuration")

        n = max(
            20,
            int(np.ceil((t1 - t0) / sample_dt)),
            int(np.ceil(np.max(np.abs(q1 - q0)) / np.deg2rad(1.0))),
        )

        for k, alpha in enumerate(np.linspace(0.0, 1.0, n + 1)):
            t = t0 + alpha * (t1 - t0)
            q = q0 + alpha * (q1 - q0)

            if not robot.in_limits(q):
                raise ValueError("Interpolated q outside joint limits")

            hoop = robot.get_hoop_pose(q)
            maze = motion_model.predict(START_TIME + t)
            relative = maze.inverse() * hoop
            s = path.inverse(relative)
            p = relative.translation
            error = float(np.linalg.norm(p - path.get_position(s)))
            if not np.isfinite(error):
                raise ValueError("Non-finite FK error")
            max_error = max(max_error, error)

            if i == 0 and k == 0:
                start_error = float(np.linalg.norm(p - path.get_position(0.0)))
            if i == len(trajectory) - 2 and k == n:
                end_error = float(np.linalg.norm(p - path.get_position(path.total_length)))

    return max_error, start_error, end_error


def run_phase(robot, robot_motion_model, maze, phase_deg, args):
    # Reset NumPy's legacy RNG so each phase gets the same initial random seed.
    np.random.seed(args.seed)

    phase_deg = float(phase_deg % 360.0)
    model = MotionModel.from_params(
        center=np.asarray(args.center, dtype=float),
        offset=np.asarray(args.offset, dtype=float),
        theta0=float(np.deg2rad(phase_deg)),
        omega=args.omega,
        z=args.z,
        t0=START_TIME,
    )
    executor, planner = make_executor(robot, robot_motion_model, maze, model)
    row = {
        "maze": maze,
        "phase_deg": phase_deg,
        "omega_rad_s": args.omega,
        "seed": args.seed,
        "status": "RRT_FAILED",
        "path_mm": float(planner.path.total_length * 1000),
        "checkpoint_commands": None,
        "compressed_commands": None,
        "passage_s": None,
        "approach_s": None,
        "max_path_error_mm": None,
        "start_error_mm": None,
        "end_error_mm": None,
        "rrt_s": None,
        "compression_s": None,
        "audit_s": None,
        "message": "",
    }

    print(f"\n=== Maze {maze} | phase {phase_deg:.1f} deg | omega {args.omega:.4f} rad/s ===", flush=True)
    tic = time.perf_counter()
    rrt_ok = executor.plan_global(START_TIME, 2.0)
    row["rrt_s"] = time.perf_counter() - tic

    if not rrt_ok:
        row["message"] = "RRT found no path"
        return row, None

    compressor = executor.compressor
    if compressor is None:
        raise RuntimeError("plan_global succeeded but compressor is missing")

    if args.tolerance is not None:
        compressor.position_tolerance = args.tolerance
    if args.compressor_dt is not None:
        compressor.sample_dt = args.compressor_dt

    checkpoints = planner.get_checkpoints(step=args.checkpoint_step)
    q_start = planner.get_q_ref(0.0).copy()
    row["checkpoint_commands"] = len(checkpoints) - 1
    row["approach_s"] = float(robot_motion_model.predict_duration(robot.get_q(), q_start))

    # Deliberately do not run the uncompressed dynamic baseline first:
    # its much longer execution time can make it infeasible even when
    # the compressed trajectory is feasible.
    tic = time.perf_counter()
    try:
        trajectory = compressor.compress_checkpoints(
            checkpoints=checkpoints,
            start_time=START_TIME,
            q_ref=q_start,
            plan_checkpoints=executor.plan_checkpoints,
        )
    except (ValueError, RuntimeError) as exc:
        row["status"] = "COMPRESS_FAILED"
        row["message"] = f"{type(exc).__name__}: {exc}"
        row["compression_s"] = time.perf_counter() - tic
        return row, None
    row["compression_s"] = time.perf_counter() - tic

    row["compressed_commands"] = max(0, len(trajectory) - 1)
    if trajectory:
        row["passage_s"] = float(trajectory[-1][0])

    tic = time.perf_counter()
    try:
        if not trajectory or not np.allclose(trajectory[0][1], q_start, atol=1e-8, rtol=0.0):
            raise ValueError("Compressor returned a different initial configuration")
        max_error, start_error, end_error = audit_trajectory(
            robot, planner.path, model, trajectory, args.audit_dt
        )
        row["max_path_error_mm"] = 1000 * max_error
        row["start_error_mm"] = 1000 * start_error
        row["end_error_mm"] = 1000 * end_error
        tolerance = compressor.position_tolerance
        if max(max_error, start_error, end_error) > tolerance + 1e-9:
            raise ValueError(f"Dense FK audit exceeded {tolerance * 1000:.2f} mm tolerance")
    except (ValueError, RuntimeError) as exc:
        row["status"] = "AUDIT_FAILED"
        row["message"] = f"{type(exc).__name__}: {exc}"
        row["audit_s"] = time.perf_counter() - tic
        return row, None
    row["audit_s"] = time.perf_counter() - tic
    row["status"] = "OK"

    # Keep only successful results for ranking and optional visualization.
    result = dict(
        row=row,
        path=planner.path,
        motion_model=model,
        trajectory=[(float(t), np.asarray(q, dtype=float).copy()) for t, q in trajectory],
        tolerance_m=float(compressor.position_tolerance),
        compressor_dt_s=float(compressor.sample_dt),
    )
    return row, result


def print_result(row):
    if row["status"] == "OK":
        print(
            f"[OK] {row['checkpoint_commands']} -> {row['compressed_commands']} moves | "
            f"passage {row['passage_s']:.3f}s | approach {row['approach_s']:.3f}s | "
            f"max error {row['max_path_error_mm']:.2f} mm | "
            f"RRT {row['rrt_s']:.2f}s | compressor {row['compression_s']:.2f}s",
            flush=True,
        )
    else:
        print(f"[{row['status']}] {row['message']}", flush=True)


def rank_key(result):
    r = result["row"]
    # Goal: fastest predicted passage; fewer commands break ties.
    return r["passage_s"], r["compressed_commands"], r["max_path_error_mm"]


def save_best(result, args, output):
    row = result["row"]
    maze = row["maze"]
    trajectory = result["trajectory"]
    payload = {
        "experiment": row,
        "units": {"time": "s", "configuration": "rad", "translation": "m"},
        "motion_model": {
            "center": list(args.center), "offset": list(args.offset),
            "z": args.z, "omega": args.omega,
            "theta0": float(np.deg2rad(row["phase_deg"])), "t0": START_TIME,
        },
        "tolerance_m": result["tolerance_m"],
        "compressor_dt_s": result["compressor_dt_s"],
        "audit_dt_s": args.audit_dt,
        "q_approach": trajectory[0][1].tolist(),
        "trajectory": [{"t": t, "q": q.tolist()} for t, q in trajectory],
        "note": "Kinematic simulation; not collision-certified or hardware-tested.",
    }
    with (output / f"best_{maze}.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    with (output / f"best_{maze}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s"] + [f"q{i + 1}_rad" for i in range(len(trajectory[0][1]))])
        writer.writerows([t, *q] for t, q in trajectory)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maze", nargs="?", default="B", type=str.upper, choices=[*TRAJECTORIES, "ALL"])
    parser.add_argument("--phase-step", type=float, default=30.0, help="Phase sweep step in degrees")
    parser.add_argument("--phases", type=float, nargs="+", help="Explicit phases in degrees")
    parser.add_argument("--omega", type=float, default=OMEGA, help="Angular velocity in rad/s")
    parser.add_argument("--center", type=float, nargs=2, default=CENTER.tolist())
    parser.add_argument("--offset", type=float, nargs=2, default=OFFSET.tolist())
    parser.add_argument("--z", type=float, default=Z)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-step", type=float, default=CHECKPOINT_STEP)
    parser.add_argument("--tolerance", type=float, default=None, help="Override compressor tolerance (m)")
    parser.add_argument("--compressor-dt", type=float, default=None, help="Override compressor sampling interval (s)")
    parser.add_argument("--audit-dt", type=float, default=0.02, help="Dense audit max time step (s)")
    parser.add_argument("--speed-model", type=Path, default=Path("calibration_dataset/robot_speed_model.json"))
    parser.add_argument("--output", type=Path, default=Path("experiments/phase_results"))
    parser.add_argument("--render", action="store_true", help="Render each maze's best successful trajectory")
    args = parser.parse_args()

    for name in ("phase_step", "checkpoint_step", "audit_dt", "tolerance", "compressor_dt"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not np.all(np.isfinite([args.omega, args.z, *args.center, *args.offset, *(args.phases or [])])):
        parser.error("Motion parameters and phases must be finite")
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("--seed must be between 0 and 2**32-1")
    return args


def main():
    args = parse_args()
    phases = args.phases if args.phases is not None else np.arange(0.0, 360.0, args.phase_step)
    phases = list(dict.fromkeys(float(p % 360.0) for p in phases))
    mazes = list(TRAJECTORIES) if args.maze == "ALL" else [args.maze]

    output = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)

    # Offline only: no initialise(), soft_home(), move_to_q(), wait(), camera.start().
    driver = CRS97(tty_dev=None)
    robot = Robot(driver)
    robot.get_q = Mock(side_effect=lambda: driver.q_home.copy())
    robot_motion_model = RobotMotionModel(str(args.speed_model))

    best = {}
    rows = []
    with (output / "phase_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = None
        for maze in mazes:
            for phase in phases:
                row, result = run_phase(robot, robot_motion_model, maze, phase, args)
                print_result(row)
                rows.append(row)

                # Write incrementally so partial results survive interruption.
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()

                if result is not None and (maze not in best or rank_key(result) < rank_key(best[maze])):
                    best[maze] = result
                    save_best(result, args, output)

    print("\n=== PHASE SUMMARY ===")
    for maze in mazes:
        group = [r for r in rows if r["maze"] == maze]
        ok_count = sum(r["status"] == "OK" for r in group)
        if maze not in best:
            print(f"{maze}: {ok_count}/{len(group)} successful phases | no feasible compressed trajectory")
            continue
        r = best[maze]["row"]
        print(
            f"{maze}: {ok_count}/{len(group)} successful phases | best {r['phase_deg']:.1f} deg | "
            f"{r['compressed_commands']} moves | {r['passage_s']:.3f}s | "
            f"error {r['max_path_error_mm']:.2f} mm"
        )
    print(f"Results: {output.resolve()}")

    if args.render and best:
        from experiments.visualize import render_trajectory
        for maze, result in best.items():
            print(f"Rendering {maze}, phase {result['row']['phase_deg']:.1f} deg")
            render_trajectory(
                robot=robot,
                path=result["path"],
                motion_model=result["motion_model"],
                trajectory=result["trajectory"],
                start_time=START_TIME,
            )


if __name__ == "__main__":
    main()
