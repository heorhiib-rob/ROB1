from semestral.planner.trajectory import *  

tr1 :list[Trajectory] = [
    Line.from_t(
        np.array([0.0, 0.0, 0.01]),
        np.array([0.0, 0.0, 0.2])
        )
]

tr2 : list[Trajectory] = [
    Line.from_t(
        np.array([0.0, 0.0, 0.01]),
        np.array([0.0, 0.0, 0.08])
        ),
    
    Line.from_t(
        np.array([0.0, 0.0, 0.08]),
        np.array([0.0, -0.07, 0.15])
        ),

    Line.from_t(
        np.array([0.0, -0.07, 0.15]),
        np.array([0.0, -0.07, 0.2])
        )
]

tr3 : list[Trajectory] = [
    Line.from_t(
        np.array([0.0, 0.0, 0.01]),
        np.array([0.0, 0.0, 0.05])
        ),
    
    Line.from_t(
        np.array([0.0, 0.0, 0.05]),
        np.array([0.0, 0.05, 0.1])
        ),

    Line.from_t(
        np.array([0.0, 0.05, 0.1]),
        np.array([-0.05, 0.05, 0.15])
        ),

    Line.from_t(
        np.array([-0.05, 0.05, 0.15]),
        np.array([-0.05, 0.05, 0.2])
        )
    
]

tr4 : list[Trajectory] = [
    Line.from_t(
        np.array([0.0, 0.0, 0.01]),
        np.array([0.0, 0.0, 0.03])
        ),

    Line.from_t(
        np.array([0.0, 0.0, 0.03]),
        np.array([0.0, -0.015, 0.045])
        ),

    Line.from_t(
        np.array([0.0, -0.015, 0.045]),
        np.array([0.0, -0.015, 0.105])
        ),

    Arc(
        start_pt=SE3(np.array([0.0, -0.015, 0.105])),
        center=np.array([0.0, 0.035, 0.105]),
        axis=np.array([-1, 0, 0]),
        angle=np.pi/2
    ),

    Line.from_t(
        np.array([0.0, 0.035, 0.155]),
        np.array([0.0, 0.085, 0.155])
    )
]

dx = 0.03 * np.tan(np.pi / 6)

tr5 : list[Trajectory] = [
    Line.from_t(
        np.array([0, 0, 0.01]),
        np.array([0, 0, 0.03])
    ),

    Line.from_t(
        np.array([0, 0, 0.03]),
        np.array([-dx, 0, 0.06])
    ),

    Line.from_t(
        np.array([-dx, 0, 0.06]),
        np.array([-dx, -0.05, 0.11])
    ),

    Arc(
        start_pt=SE3(np.array([-dx, -0.05, 0.11])),
        center=np.array([-dx, 0, 0.11]),
        angle=np.pi/2,
        axis=np.array([-1, 0, 0])
    ),

    Line.from_t(
        np.array([-dx, 0, 0.16]),
        np.array([0.05 - dx, 0.05, 0.16])
    ),

    Line.from_t(
        np.array([0.05 - dx, 0.05, 0.16]),
        np.array([0.05 - dx, 0.1, 0.16])
    )
]

TRAJECTORIES : dict[str, list[Trajectory]] = {
    "A" : tr1,
    "B" : tr2,
    "C" : tr3,
    "D" : tr4,
    "E" : tr5
}
