import numpy as np
from typing import Self

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3

class MotionModel:
    def __init__(self) -> None:
        self.t0 = 0
        self.theta0 = 0
        self.omega = 0
        self.center = np.zeros(2)
        self.offset = np.zeros(2)
        self.z = 0
        self.fitted = False

    @classmethod
    def from_params(
        cls,
        center: np.ndarray,
        offset: np.ndarray,
        theta0: float,
        omega: float,
        z: float = 0.0,
        t0: float = 0.0
    ) -> Self:

        res = cls()

        res.center = np.asarray(center, dtype=float).copy()
        res.offset = np.asarray(offset, dtype=float).copy()

        res.theta0 = theta0
        res.omega = omega
        res.z = z
        res.t0 = t0

        res.fitted = True

        return res
    
    def fit(
            self,
            timestamps : np.ndarray,
            poses : list[SE3]
    ) -> bool:
        """
        Estimates mazes motion by camera

        params : 
        timestamps : np.ndarray timestamps of maze poses 
        poses : list[SE3] a list of poses respective to timestamps
        """
        n_t = len(timestamps)
        n_p = len(poses)

        if n_t != n_p :
            return False

        if n_t < 3:
            return False

        self.t0 = timestamps[0] # starting point of motion

        t = timestamps - self.t0
        angles = np.array([
            np.arctan2(pose.rotation.rot[1,0],
                        pose.rotation.rot[0,0])
            for pose in poses
        ])

        # angular speed aproximation
        angles = np.unwrap(angles)

        A_theta = np.column_stack([np.ones_like(t), t])

        self.theta0, self.omega = np.linalg.lstsq(A_theta, angles)[0]
        self.theta0 += np.deg2rad(0)
        print(f"Rotation model :: theta0 :{self.theta0}; omega : {self.omega}")

        #rotation center and offset apoximation

        self.z = float(np.mean([
            pose.translation[2] for pose in poses
        ]))

        if np.ptp(angles) < np.deg2rad(0.5):
            self.omega = 0.0

            self.center = np.mean([
                pose.translation[:2] for pose in poses
            ], axis=0)

            self.offset = np.zeros(2)

            print(f"Pose model :: center : {self.center}; offset : {self.offset}")

            self.fitted = True
            return True

        A_xy = np.zeros((2 * n_p, 4))
        b_xy = np.zeros(2 * n_p)

        for i, (pose, theta) in enumerate(zip(poses, angles)):
            c = np.cos(theta)
            s = np.sin(theta)

            A_xy[2*i]     = [1, 0, c, -s]
            A_xy[2*i + 1] = [0, 1, s,  c]

            b_xy[2*i]     = pose.translation[0]
            b_xy[2*i + 1] = pose.translation[1]

        params = np.linalg.lstsq(A_xy, b_xy, rcond=None)[0]

        self.center = params[:2]
        self.offset = params[2:]

        print(f"Pose model :: center : {self.center}; offset : {self.offset}")

        self.fitted = True
        return True

    def candidate_start_times(
            self,
            after : float,
            n_samples : int = 12
    ) -> np.ndarray:

        if abs(self.omega) < 1e-9:
            return np.array([after])

        period = 2 * np.pi / abs(self.omega)

        return after + np.linspace(
            0.0,
            period,
            n_samples,
            endpoint=False
        )

    def predict(self, timestamp : float) -> SE3:
        theta = self.theta0 + self.omega * (timestamp - self.t0)

        R = SO3().rz(theta)

        p_xy = self.center + R.rot[:2, :2] @ self.offset
        p = np.array([p_xy[0], p_xy[1], self.z])

        #print(f"Origin : {p}")
        #print(f"Yaw    : {theta}")

        return SE3(translation=p, rotation=R)