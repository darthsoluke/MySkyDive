"""Contact kinematics in table metres. No object pose or velocity inputs."""

import numpy as np


def _cross_rows(a, b):
    # The patch matrices always have shape (N, 3).
    x, y, z = a.T
    u, v, w = b.T
    out = np.empty_like(a)
    out[:, 0] = y * w - z * v
    out[:, 1] = z * u - x * w
    out[:, 2] = x * v - y * u
    return out


def fingertip_rotation(data, root, bodies, points):
    """Fit rigid twist to sticking patches, after eliminating translation.

    The origin of MuJoCo's spatial velocity is the root subtree COM.
    A small length-squared regularizer damps nearly collinear contacts.
    """
    tw = data.cvel[bodies]
    velocity = tw[:, 3:] + _cross_rows(tw[:, :3], points - data.subtree_com[root])
    r = points - points.mean(axis=0)
    moment = r.T @ r
    rhs = _cross_rows(r, velocity).sum(axis=0)
    return np.linalg.solve((moment.trace() + 5e-6) * np.eye(3) - moment, rhs)


class SlipEstimator:
    """Short load history and motion cues for incipient slip."""

    def __init__(self):
        self.force = np.zeros(5)
        self.centres = np.zeros((5, 3))
        self.load = np.zeros(3)
        self.key = None
        self.opposed = False

    def score(self, sample):
        f = sample.force
        load = sample.wrench[:3]
        risk = 0.0
        if sample.key and sample.key == self.key:
            active = (self.force > 0.1) & (f > 0.1)
            shift = sample.centre - self.centres
            travel = np.sqrt((np.einsum("ij,ij->i", shift, shift) * active).max())
            loss = max(0.0, (self.force - f).max())
            change = np.linalg.norm(load - self.load)
            # A lightly loaded patch can sit at the cone limit in a stable
            # grasp. Require a significant load fraction or corroboration.
            risk = min(
                1.0,
                0.18 * sample.saturated
                + 0.08 * min(1.0, travel / 0.001)
                + 0.36 * min(1.0, sample.slip_speed / 0.004)
                + 0.12 * min(1.0, loss)
                + 0.55 * min(1.0, max(0.0, change - 0.05) / 0.18)
                + 0.6 * int(self.opposed and not sample.opposed),
            )
        self.key = sample.key
        self.force[:] = f
        self.centres[:] = sample.centre
        self.load[:] = load
        self.opposed = sample.opposed
        return float(risk)
