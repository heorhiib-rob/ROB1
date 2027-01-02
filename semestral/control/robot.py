import numpy as np

from robotics_toolbox.core.se3 import SE3
from robotics_toolbox.core.so3 import SO3
from ctu_crs import CRS93, CRS97

class Robot:
    """
    A wrapper class for CRS93 and CRS97 drivers
    """
    def __init__(self, driver : CRS97 | CRS93 | None = None):
        if driver is None:
            raise ValueError("No driver")
        
        self.driver = driver

        self.flange_to_hoop =SE3(
            translation = np.array([-0.135, 0.0, 0.0]),
            rotation = SO3()
        )
        self.base = np.zeros(3)

    def get_q(self) -> np.ndarray:
        """
        Get current joint configuration
        """
        return self.driver.get_q()

    def get_flange_pose(self, q : np.ndarray | None = None) -> SE3:
        """
        Forward kinematics solution
        """
        if q is None: # ! for tests
            cfg = self.get_q()
        else:
            cfg = q
        return SE3.from_homogeneous(self.driver.fk(cfg))
    
    def get_hoop_pose(self, q : np.ndarray | None = None) -> SE3:
        """
        Get pose of the instruments center
        """
        if q is None: # ! for tests
            cfg = self.get_q()
        else:
            cfg = q
        return self.get_flange_pose(cfg) * self.flange_to_hoop 

    def orient_hoop(self, hoop_pose : SE3):
        """
        Orient the hoop attachment towards the robot base
        while preserving the hoop position and normal.
        """

        normal = hoop_pose.rotation.rot[:, 2]
        d = self.base - hoop_pose.translation 

        # projection on the instruments x axis
        x = d - (d @ normal) * normal

        if np.linalg.norm(x) < 1e-9:
            x = hoop_pose.rotation.rot[:, 0] # d is parallel to x

        # orientation of the instrument
        x = x / np.linalg.norm(x)

        y = np.cross(normal, x)

        R = np.column_stack([x, y, normal])

        return SE3(
            hoop_pose.translation,
            SO3(R)
        )
  
    def solve_ik(
            self, 
            hoop_pose : SE3,
            q_ref : np.ndarray,
            orient: bool = True
            ) -> np.ndarray: 

        if orient:
            hoop_pose = self.orient_hoop(hoop_pose)
        
        solutions = self.get_ik_candidates(hoop_pose)

        best_sol = None
        best_err = float("inf")
        for sol in solutions:
            if not self.driver.in_limits(sol):
                continue

            err = np.linalg.norm(q_ref - sol)

            if err < best_err:
                best_err = err
                best_sol = sol

        if best_sol is None:
            raise ValueError("No IK solutions")

        return best_sol

    def get_ik_candidates(
            self,
            hoop_pose : SE3
    ) -> list[np.ndarray]:
        flange_pose = hoop_pose * self.flange_to_hoop.inverse()

        solutions = self.driver.ik(
            flange_pose.homogeneous()
        )

        res = []
        for sol in solutions:
            if not np.all(np.isfinite(sol)):
                continue

            if not self.driver.in_limits(sol):
                continue

            res.append(sol)

        return res

    def move_to_q(self, q : np.ndarray, min_time : float | None = None) -> None:
        self.driver.move_to_q(q, min_time = min_time)

    def wait(self) -> None:
        self.driver.wait_for_motion_stop()

    def in_limits(self, q: np.ndarray) -> bool:
        return self.driver.in_limits(q)

    def soft_home(self) :
        self.driver.soft_home()