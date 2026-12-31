import numpy as np
import json

from pathlib import Path

class RobotMotionModel:
	def __init__(self, filename : str | Path):
		with open(filename, "r", encoding="utf-8") as f:
			data = json.load(f)
		
		self.speed = data["speed"]
		self.acceleration = data["acceleration"]
		
		self.joints = data["model"]["joints"]
		self.n_joints = len(self.joints)
		
		self.a = np.asarray([
			self.joints[str(i)]["a"] for i in range(self.n_joints)
		])
			
		self.b = np.asarray([
			self.joints[str(i)]["b"] for i in range(self.n_joints)
		])

	def predict_duration(
		self,
		q_start : np.ndarray,
		q_end : np.ndarray
	) -> float:
		
		q_start = np.asarray(q_start, dtype=float)
		q_end = np.asarray(q_end, dtype=float)

		if q_start.shape != (self.n_joints,):
			raise ValueError("Invalid q_start shape")

		if q_end.shape != (self.n_joints,):
			raise ValueError("Invalid q_end shape")
		
		delta = np.abs(q_end - q_start)

		moving = delta > 1e-9

		if not np.any(moving):
			return 0.0
		
		durations = self.a[moving] + self.b[moving] * delta[moving]

		return float(np.max(durations))

	def predict_q(
		self,
		q_start : np.ndarray,
		q_end : np.ndarray,
		t : float
	) -> np.ndarray:

		q_start = np.asarray(q_start, dtype=float)
		q_end = np.asarray(q_end, dtype=float)

		duration = self.predict_duration(q_start, q_end)

		if duration <= 1e-9:
			return q_end.copy()
		
		alpha = np.clip(t/duration, 0.0, 1.0)

		return q_start + alpha * (q_end - q_start)
