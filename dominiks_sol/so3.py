#!/usr/bin/env python
#
# Copyright (c) CTU -- All Rights Reserved
# Created on: 2023-07-4
#     Author: Vladimir Petrik <vladimir.petrik@cvut.cz>
#

"""Module for representing 3D rotation."""

from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike


class SO3:
    """This class represents an SO3 rotations internally represented by rotation
    matrix."""

    def __init__(self, rotation_matrix: ArrayLike | None = None) -> None:
        """Creates a rotation transformation from rot_vector."""
        super().__init__()
        self.rot: np.ndarray = (
            np.asarray(rotation_matrix) if rotation_matrix is not None else np.eye(3)
        )

    @staticmethod
    def exp(rot_vector: ArrayLike) -> SO3:
        """Compute SO3 transformation from a given rotation vector, i.e. exponential
        representation of the rotation."""
        v = np.asarray(rot_vector)
        assert v.shape == (3,)
        t = SO3()
        # todo HW01: implement Rodrigues' formula, t.rot = ...
        # Velikost je úhel a směr je osa
        theta = np.linalg.norm(rot_vector)
        if theta == 0:
            t.rot = np.eye(3)
        else:
            axis = rot_vector / theta
            skew =np.array([
                [0,    -axis[2],  axis[1]],
                [axis[2],  0,    -axis[0]],
                [-axis[1], axis[0],  0]
                ])
            t.rot = np.eye(3) + np.sin(theta) * skew + (1 - np.cos(theta)) * skew @ skew
        return t

    def log(self) -> np.ndarray:
        """Compute rotation vector from this SO3"""
        # todo HW01: implement computation of rotation vector from this SO3
        if np.allclose(self.rot, np.eye(3)):
            return np.zeros(3)

        if np.trace(self.rot) == -1:
            if not np.isclose(self.rot[2, 2], -1):
                v = (
                    1 / np.sqrt(2 * (1 + self.rot[2, 2]))
                    * np.array([
                        self.rot[0, 2],
                        self.rot[1, 2],
                        1 + self.rot[2, 2],
                    ])
                )
            elif not np.isclose(self.rot[1, 1], -1):
                v = (
                    1 / np.sqrt(2 * (1 + self.rot[1, 1]))
                    * np.array([
                        self.rot[0, 1],
                        1 + self.rot[1, 1],
                        self.rot[2, 1],
                    ])
                )
            elif not np.isclose(self.rot[0, 0], -1):
                v = (
                    1 / np.sqrt(2 * (1 + self.rot[0, 0]))
                    * np.array([
                        1 + self.rot[0, 0],
                        self.rot[1, 0],
                        self.rot[2, 0],
                    ])
                )
            else:
                raise ZeroDivisionError

            return np.pi * v

        theta = np.arccos(0.5 * (np.trace(self.rot) - 1))

        axis = (
            1 / (2 * np.sin(theta))
            * np.array([
                self.rot[2, 1] - self.rot[1, 2],
                self.rot[0, 2] - self.rot[2, 0],
                self.rot[1, 0] - self.rot[0, 1],
            ])
        )

        return theta * axis

    def __mul__(self, other: SO3) -> SO3:
        """Compose two rotations, i.e., self * other"""
        # todo: HW01: implement composition of two rotation.
        return SO3(self.rot @ other.rot)

    def inverse(self) -> SO3:
        """Return inverse of the transformation."""
        # todo: HW01: implement inverse, do not use np.linalg.inverse()
        return SO3(self.rot.T)

    def act(self, vector: ArrayLike) -> np.ndarray:
        """Rotate given vector by this transformation."""
        v = np.asarray(vector)
        assert v.shape == (3,)
        return self.rot @ v

    def __eq__(self, other: SO3) -> bool:
        """Returns true if two transformations are almost equal."""
        return np.allclose(self.rot, other.rot)

    @staticmethod
    def rx(angle: float) -> SO3:
        """Return rotation matrix around x axis."""
        # todo: HW1opt: implement rx
        c = np.cos(angle)
        s = np.sin(angle)
        mat = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        return SO3(mat)

    @staticmethod
    def ry(angle: float) -> SO3:
        """Return rotation matrix around y axis."""
        # todo: HW1opt: implement ry
        c = np.cos(angle)
        s = np.sin(angle)
        mat = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return SO3(mat)

    @staticmethod
    def rz(angle: float) -> SO3:
        """Return rotation matrix around z axis."""
        # todo: HW1opt: implement rz
        c = np.cos(angle)
        s = np.sin(angle)
        mat = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return SO3(mat)

    @staticmethod
    def from_quaternion(q: ArrayLike) -> SO3:
        """Compute rotation from quaternion in a form [qx, qy, qz, qw]."""
        # todo: HW1opt: implement from quaternion
        return SO3.exp(2*np.arccos(q[3]) * q[0:3]/np.linalg.norm(q[0:3]))

    def to_quaternion(self) -> np.ndarray:
        """Compute quaternion from self."""
        # todo: HW1opt: implement to quaternion
        qw = 1/2 * np.sqrt(1 + np.trace(self.rot))
        if qw == 0:
            raise ValueError("Rotation by 180 deg")
        qx = (self.rot[2, 1] - self.rot[1, 2])/(4*qw)
        qy = (self.rot[0, 2] - self.rot[2, 0])/(4*qw)
        qz = (self.rot[1, 0] - self.rot[0, 1])/(4*qw)
        
        q = np.array([qx, qy, qz, qw])
        return q

    @staticmethod
    def from_angle_axis(angle: float, axis: ArrayLike) -> SO3:
        """Compute rotation from angle axis representation."""
        # todo: HW1opt: implement from angle axis
        vec_len = np.linalg.norm(axis)
        if vec_len == 0:
            raise ValueError("No axis was given")
        vec = axis / vec_len
        return SO3.exp(angle*vec)

    def to_angle_axis(self) -> tuple[float, np.ndarray]:
        """Compute angle axis representation from self."""
        # todo: HW1opt: implement to angle axis
        vec = self.log()
        theta = np.linalg.norm(vec)
        if theta == 0:
            return 0, np.zeros(3)
        return theta, vec / theta
       
    @staticmethod
    def from_euler_angles(angles: ArrayLike, seq: list[str]) -> SO3:
        """Compute rotation from euler angles defined by a given sequence.
        angles: is a three-dimensional array of angles
        seq: is a list of axis around which angles rotate, e.g. 'xyz', 'xzx', etc.
        """
        # todo: HW1opt: implement from euler angles
        rot = SO3()
        for i, axis in enumerate(seq):
            if axis == 'x':
                rot *= SO3.rx(angles[i])
            elif axis == 'y':
                rot *= SO3.ry(angles[i])
            elif axis == 'z':
                rot *= SO3.rz(angles[i]) 
        return rot

    def __hash__(self):
        return id(self)
