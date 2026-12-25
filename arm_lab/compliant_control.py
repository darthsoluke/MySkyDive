"""Bounded 500 Hz task-space admittance. Units are SI internally."""

import numpy as np


class Admittance:
    def __init__(self, axis, dt, limit, stiffness=650.0):
        n = np.asarray(axis, float)
        self.motion = np.outer(n, n) / (n @ n)
        self.force = np.eye(3) - self.motion
        self.dt = dt
        self.limit = limit
        self.k = stiffness
        self.velocity = np.zeros(3)
        self.delta = np.zeros(3)
        self.over = 0

    def step(self, velocity, measured, target):
        magnitude = np.linalg.norm(measured)
        self.over = self.over + 1 if magnitude > self.limit else 0
        if self.over >= 3 or magnitude > 2 * self.limit:
            raise ValueError("Blocked · 接触超力")
        self.velocity += (
            self.dt * (target - measured - 38 * self.velocity - self.k * self.delta) / 0.45
        )
        np.clip(self.velocity, -0.04, 0.04, out=self.velocity)
        self.delta += self.dt * (self.force @ self.velocity)
        np.clip(self.delta, -0.004, 0.004, out=self.delta)
        return self.motion @ velocity + self.force @ self.velocity
