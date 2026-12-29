"""Offline RRT experiment: CRS97 FK/IK only. Run from ROB1 root.

Default scenario replays five poses from the failure log (28 Dec), with a
synthetic continuous frame and interpolation between the observations.
No camera, serial connection, initialization, homing or movement.
"""
import argparse
import csv
import json
from pathlib import Path as FilePath
from time import perf_counter

import numpy as np
from ctu_crs import CRS97
from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from semestral.control.robot import Robot
from semestral.planner.search.state import SearchState
from semestral.planner.search.space import SearchSpace
from semestral.planner.search.problem import SearchProblem
from semestral.planner.search.rrt import RRT


# Transcribed from the user's log. Already in base coordinates, not maze coordinates.
POSITIONS = np.array([
    [.55157528, -.13697303, .2226835],
    [.55104542, -.13695055, .22215317],
    [.55051557, -.13692807, .22162284],
    [.54998572, -.1369056, .22109251],
    [.54945586, -.13688312, .22056218],
])
NORMALS = np.array([
    [-.62121907, .02635359, -.78319369],
    [-.63600494, .02698084, -.77121317],
    [-.65039369, .02759125, -.75909602],
    [-.66438123, .02818463, -.74686224],
    [-.67796492, .02876088, -.7345314],
])


class StaticMotion:
    def __init__(self, pose):
        self.pose = pose

    def predict(self, timestamp):
        return self.pose


class ReplayPath:
    def __init__(self):
        self.knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(POSITIONS,axis=0),axis=1))]
        self.total_length = float(self.knots[-1])

    def get_pose(self, s):
        # Linear interpolation of observed points/normals, normalize normal.
        p = np.array([np.interp(s,self.knots,a) for a in POSITIONS.T])
        z = np.array([np.interp(s,self.knots,a) for a in NORMALS.T])
        z /= np.linalg.norm(z)
        # Match old orient_hoop heuristic for phi=0 in this replay.
        x = -p + (p @ z)*z
        x /= np.linalg.norm(x)
        y = np.cross(z,x)
        return SE3(p,SO3(np.column_stack((x,y,z))))


def zero_state(s, phi=0., u=0., v=0.):
    return SearchState(s=float(s),phi=float(phi),u=float(u),v=float(v))


def baseline(problem, driver, progress, start_phi):
    rows = []
    for s in progress:
        x = zero_state(s,start_phi)
        hoop = problem.get_pose(x)
        flange = hoop * problem.robot.flange_to_hoop.inverse()
        raw = driver.ik(flange.homogeneous())
        finite = [q for q in raw if np.all(np.isfinite(q))]
        valid = [q for q in finite if driver.in_limits(q)]
        rows.append((float(s),len(finite),len(valid),
                     min((abs(np.rad2deg(q[4])) for q in finite),default=np.nan)))
    return np.asarray(rows)


def find_start(
        problem: SearchProblem,
        q_ref: np.ndarray
) -> tuple[SearchState, np.ndarray] | None:

    best : tuple[SearchState, np.ndarray] | None = None
    best_error = float("inf")

    for phi in np.linspace(-np.pi, np.pi, 360, endpoint=False):
        state = zero_state(0., phi)

        for cfg in problem.get_candidates(state):
            if not problem.validate_configuration(state, cfg):
                continue

            error = (
                np.linalg.norm(cfg - q_ref)
                + 0.5 * abs(state.phi)
            )

            if error < best_error:
                best_error = error
                best = (state, cfg)

    return best


def probe_endpoint(problem):
    """Coarse feasibility grid, not a proof of feasibility/infeasibility."""
    s=problem.space.path.total_length
    radius=problem.space.clearance
    offsets=[(0.,0.)]
    if radius>0:
        # Stay just within the disk to avoid floating-point boundary rejection.
        for r in (.5*radius,.999*radius):
            offsets.extend((r*np.cos(a),r*np.sin(a)) for a in np.linspace(0,2*np.pi,8,endpoint=False))
    count=0
    best=None
    for u,v in offsets:
        for phi in np.linspace(-np.pi,np.pi,24,endpoint=False):
            x=zero_state(s,phi,u,v)
            for q in problem.get_candidates(x):
                if not problem.validate_configuration(x,q):
                    continue
                count+=1
                score=float(abs(q[4]))
                if best is None or score<best['abs_q5_rad']:
                    best=dict(phi_deg=float(np.rad2deg(phi)),u_mm=float(1000*u),
                              v_mm=float(1000*v),abs_q5_rad=score)
    return dict(grid_size=len(offsets)*24,valid_ik_count=count,best_q5_sample=best)


def audit(problem, path, driver):
    s = np.array([x.s for x,q in path])
    q = np.array([q for x,q in path])
    errors = []
    for x,cfg in path:
        actual = problem.robot.get_hoop_pose(cfg)
        desired = problem.get_pose(x)
        dp = np.linalg.norm(actual.translation-desired.translation)
        relative = desired.rotation.rot.T @ actual.rotation.rot
        dr = np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))
        errors.append((dp,np.rad2deg(dr)))
    errors = np.asarray(errors)
    dq = np.diff(q,axis=0)
    dt = np.diff(s)/problem.speed
    min_margin = np.min(np.minimum(q-driver.q_min, driver.q_max-q))
    # Nominal speeds only, not hardware/controller verification; no accelerations certified.
    velocity = np.abs(dq)/dt[:,None] if len(dt) and np.all(dt>0) else np.empty((0,6))
    return dict(
        samples=len(path),
        final_progress_m=float(s[-1]),
        max_offset_mm=float(1000*max(np.hypot(x.u,x.v) for x,q in path)),
        max_position_error_mm=float(1000*np.max(errors[:,0])),
        max_orientation_error_deg=float(np.max(errors[:,1])),
        max_joint_step_rad=float(np.max(np.abs(dq))) if len(dq) else 0.,
        minimum_joint_margin_deg=float(np.rad2deg(min_margin)),
        max_nominal_joint_speed_deg_s=np.rad2deg(np.max(velocity,axis=0)).tolist() if len(velocity) else None,
        strictly_increasing_s=bool(np.all(np.diff(s)>0)),
        all_configurations_valid=all(problem.validate_configuration(x,cfg) for x,cfg in path),
        endpoint_reached=bool(s[-1]>=problem.space.path.total_length-1e-9),
    )


def save_csv(file, path):
    with file.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['s_m','phi_rad','u_m','v_m']+[f'q{i}_rad' for i in range(1,7)])
        for x,q in path:
            writer.writerow([x.s,x.phi,x.u,x.v,*q])


def plot(file, planner, path, baseline_rows, driver, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    tree,roll,offset,joints,counts,wrist=ax.flat
    for node in planner.nodes:
        if node.parent is not None:
            parent=planner.nodes[node.parent].state
            x=node.state
            # Plot shortest angular arc, avoiding artificial lines across +/-180.
            deg=np.rad2deg(np.unwrap([parent.phi,x.phi]))
            tree.plot(np.array([parent.s,x.s])*1000,deg,color='#9099a5',alpha=.25,lw=.6)
    if path:
        states,cfg=zip(*path)
        s=1000*np.array([x.s for x in states])
        phi=np.rad2deg(np.unwrap([x.phi for x in states]))
        tree.plot(s,phi,color='tab:orange',lw=2,label='solution')
        tree.legend()
        roll.plot(s,phi)
        u=1000*np.array([x.u for x in states]); v=1000*np.array([x.v for x in states])
        offset.plot(s,u,label='u'); offset.plot(s,v,label='v')
        offset.plot(s,np.hypot(u,v),label='radius')
        offset.axhline(planner.problem.space.clearance*1000,color='k',ls='--',label='disk bound')
        offset.legend()
        q=np.rad2deg(np.array(cfg))
        for i in range(6):
            joints.plot(s,q[:,i],label=f'q{i+1}')
        joints.legend(ncol=2,fontsize=8)
        wrist.plot(s,q[:,4],label='q5, RRT')
        wrist.axhline(np.rad2deg(driver.q_min[4]),color='r',ls='--')
        wrist.axhline(np.rad2deg(driver.q_max[4]),color='r',ls='--',label='q5 limits')
    else:
        for a in (roll,offset,joints):
            a.text(.5,.5,'No path found',ha='center',va='center',transform=a.transAxes)
    counts.plot(baseline_rows[:,0]*1000,baseline_rows[:,1],'.-',label='finite raw IK')
    counts.plot(baseline_rows[:,0]*1000,baseline_rows[:,2],'.-',label='in joint limits')
    counts.legend()
    wrist.plot(baseline_rows[:,0]*1000,baseline_rows[:,3],':',label='baseline min |q5|, raw IK')
    if not path:
        wrist.axhline(np.rad2deg(driver.q_max[4]),color='r',ls='--',label='positive q5 limit')
    wrist.legend(fontsize=8)
    for a,title,ylabel in zip(ax.flat,['RRT tree (projection)','Roll, unwrapped','Transverse offset','Joint trajectory','Fixed-roll baseline','Wrist diagnostic'],
                              ['phi [deg]','phi [deg]','offset [mm]','angle [deg]','IK count','angle [deg]']):
        a.set(title=title,xlabel='s [mm]',ylabel=ylabel)
        a.grid(alpha=.25)
    fig.suptitle(label+' | kinematic simulation only')
    fig.savefig(file,dpi=150)
    plt.close(fig)


def scan_reachability(problem: SearchProblem) -> None:

    for s in np.linspace(0.055, 0.080, 26):

        reachable = 0

        for phi in np.linspace(-np.pi, np.pi, 360, endpoint=False):

            state = SearchState(
                s=float(s),
                phi=float(phi),
                u=0.0,
                v=0.0
            )

            candidates = problem.get_candidates(state)

            if candidates:
                reachable += 1

        print(
            f"s = {s * 1000:.1f} mm | "
            f"Reachable orientations = {reachable}/360"
        )

def scan_clearance(
        problem: SearchProblem,
        s: float
) -> None:

    clearance = problem.space.clearance
    reachable = 0
    tested = 0

    for r in np.linspace(0.0, clearance, 4):

        for theta in np.linspace(0.0, 2*np.pi, 16, endpoint=False):

            u = r * np.cos(theta)
            v = r * np.sin(theta)

            for phi in np.linspace(-np.pi, np.pi, 72, endpoint=False):

                state = SearchState(
                    s=float(s),
                    phi=float(phi),
                    u=float(u),
                    v=float(v)
                )

                if not problem.space.in_bounds(state):
                    continue

                tested += 1

                if problem.get_candidates(state):
                    reachable += 1

    print(
        f"Clearance = {clearance * 1000:.1f} mm | "
        f"s = {s * 1000:.1f} mm | "
        f"Reachable = {reachable}/{tested}"
    )

def run(args):
    driver = CRS97(tty_dev=None)
    robot = Robot(driver)

    robot.flange_to_hoop = SE3(
        np.array(args.tcp),
        SO3.rz(np.deg2rad(args.tcp_yaw_deg))
        * SO3.ry(np.deg2rad(args.tcp_pitch_deg))
        * SO3.rx(np.deg2rad(args.tcp_roll_deg))
    )

    # Initialize maze and static motion model
    if args.maze == "replay":
        path = ReplayPath()
        model = StaticMotion(SE3())
        progress = path.knots
    else:
        from semestral.planner.mazes import TRAJECTORIES
        from semestral.planner.path import Path

        segments = TRAJECTORIES[args.maze]

        path = Path([
            segment.reverse()
            for segment in reversed(segments)
        ])

        for s in np.linspace(0.040, 0.042, 21):

            R1 = path.get_pose(s).rotation.rot
            R2 = path.get_pose(s + 0.0001).rotation.rot

            R_delta = R1.T @ R2

            angle = np.arccos(
                np.clip(
                    (np.trace(R_delta) - 1.0) / 2.0,
                    -1.0,
                    1.0
                )
            )

            #print(
            #    f"s = {s:.6f} | "
            #    f"Rotation step = {np.rad2deg(angle):.3f} deg"
            #)

        model = StaticMotion(
            SE3(
                args.origin,
                SO3.rz(np.deg2rad(args.yaw_deg))
            )
        )

        progress = np.linspace(
            0.0,
            path.total_length,
            101
        )

    args.output.mkdir(parents=True, exist_ok=True)

    records = []

    # Fixed orientation for baseline comparison
    start = zero_state(
        0.0,
        np.deg2rad(args.start_phi_deg)
    )

    for clearance_mm in args.clearance_mm:
        for seed in args.seeds:

            np.random.seed(seed)

            # Initialize search
            space = SearchSpace(
                path,
                clearance_mm / 1000.0
            )

            problem = SearchProblem(
                space,
                robot,
                model,
                0.0,
                args.speed
            )

            if clearance_mm == 0:
                scan_reachability(problem)

            planner = RRT(
                problem,
                step_size=args.step_size,
                max_iterations=args.iterations,
                goal_bias=args.goal_bias
            )

            tag = f"{args.maze}_c{clearance_mm:g}mm_seed{seed}"

            # Baseline
            row = baseline(
                problem,
                driver,
                progress,
                start.phi
            )

            np.savetxt(
                args.output / (tag + "_baseline.csv"),
                row,
                delimiter=",",
                header=(
                    "s_m,"
                    "finite_raw_ik,"
                    "valid_limits_ik,"
                    "min_abs_raw_q5_deg"
                ),
                comments=""
            )

            # Search for a valid initial configuration
            t = perf_counter()

            initial = find_start(
                problem,
                driver.q_home
            )

            initial_elapsed = perf_counter() - t

            result = None
            initial_phi = None

            # RRT planning
            t = perf_counter()

            if initial is not None:

                start_state, q_start = initial

                initial_phi = float(
                    np.rad2deg(start_state.phi)
                )

                print(
                    f"[RRT] {tag} | "
                    f"Initial phi: {initial_phi:.2f} deg",
                    flush=True
                )

                result = planner.plan(
                    start_state,
                    q_start
                )

            else:
                print(
                    f"[RRT] {tag} | No initial configuration",
                    flush=True
                )

            elapsed = perf_counter() - t

            # Collect experiment statistics
            record = dict(
                scenario=args.maze,
                clearance_mm=clearance_mm,
                seed=seed,
                start_found=initial is not None,
                start_phi_deg=initial_phi,
                initial_seconds=initial_elapsed,
                tree_nodes=len(planner.nodes),
                seconds=elapsed,
                baseline_valid_ik_counts=(
                    row[:, 2].astype(int).tolist()
                ),
                endpoint_probe=probe_endpoint(problem),
                found=result is not None
            )

            # Validate and save the resulting trajectory
            if result is not None:

                record.update(
                    audit(problem, result, driver)
                )

                save_csv(
                    args.output / (tag + "_path.csv"),
                    result
                )

            else:
                record["furthest_s_m"] = max(
                    (node.state.s for node in planner.nodes),
                    default=0.0
                )

            # Generate graphs
            plot(
                args.output / (tag + ".png"),
                planner,
                result,
                row,
                driver,
                tag
            )

            records.append(record)

            print(
                json.dumps(record, ensure_ascii=False),
                flush=True
            )

    # Save experiment summary
    summary = dict(
        assumptions=dict(
            tcp_translation_m=args.tcp,
            tcp_rpy_deg=[
                args.tcp_roll_deg,
                args.tcp_pitch_deg,
                args.tcp_yaw_deg
            ],
            speed_m_s=args.speed,
            step_size=args.step_size,
            iterations=args.iterations,
            goal_bias=args.goal_bias,
            baseline_phi_deg=args.start_phi_deg,
            start_branch="nearest home across sampled initial rolls",
            geometry="kinematics only; no collision or controller guarantees",
            maze_origin_m=args.origin,
            maze_yaw_deg=args.yaw_deg
        ),

        q_min_deg=np.rad2deg(driver.q_min).tolist(),
        q_max_deg=np.rad2deg(driver.q_max).tolist(),

        results=records
    )

    (args.output / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maze',choices=['replay','A','B','C','D','E'],default='replay')
    parser.add_argument('--origin',type=float,nargs=3,help='Required for A-E: measured maze origin in robot base [m]')
    parser.add_argument('--yaw-deg',type=float,default=0.)
    parser.add_argument('--tcp',type=float,nargs=3,default=[-.135,0.,0.])
    parser.add_argument('--tcp-roll-deg',type=float,default=0.)
    parser.add_argument('--tcp-pitch-deg',type=float,default=0.)
    parser.add_argument('--tcp-yaw-deg',type=float,default=0.)
    parser.add_argument('--start-phi-deg',type=float,default=0.)
    parser.add_argument('--clearance-mm',type=float,nargs='+',default=[0.,5.,10.,20.])
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    parser.add_argument('--iterations',type=int,default=1000)
    parser.add_argument('--step-size',type=float,default=.02)
    parser.add_argument('--goal-bias',type=float,default=.1)
    parser.add_argument('--speed',type=float,default=.015)
    parser.add_argument('--output',type=FilePath,default=FilePath('experiments/results/rrt'))
    args=parser.parse_args()
    if args.maze!='replay' and args.origin is None:
        parser.error('--origin x y z is required for an actual maze')
    numeric=[*args.tcp,args.tcp_roll_deg,args.tcp_pitch_deg,args.tcp_yaw_deg,
             args.start_phi_deg,args.yaw_deg,*args.clearance_mm,args.speed,args.step_size,args.goal_bias,
             *(args.origin or [])]
    if not np.all(np.isfinite(numeric)) or min(args.clearance_mm)<0 or args.speed<=0 or args.step_size<=0 or args.iterations<1 or not 0<=args.goal_bias<=1 or not -180<=args.start_phi_deg<=180 or any(not 0<=s<2**32 for s in args.seeds):
        parser.error('Invalid numeric arguments')
    run(args)


if __name__=='__main__':
    main()
