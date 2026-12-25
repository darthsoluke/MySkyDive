"""Read-only ShadowBackend digital twin mirroring RobotIO streams and quantifying residuals.

HARDWARE SAFETY INVARIANT:
ShadowBackend NEVER writes to any physical robot. It strictly requires
`RobotIO.allow_write == False` and refuses all actuation/write RPCs.
"""

from collections import deque
from dataclasses import dataclass
from time import monotonic_ns

import mujoco as mj
import numpy as np
from robot_io import JointState, RobotError, RobotIO
from wet_cell import WetCell


@dataclass(frozen=True, slots=True)
class ShadowResidual:
    seq: int
    stamp_ns: int
    age_ms: float
    q_rms_deg: float
    q_max_deg: float
    right_tcp_err_mm: float
    left_tcp_err_mm: float
    estop: bool
    enabled: bool


class ShadowBackend:
    """Read-only mirrored digital twin comparing live/replayed RobotIO states to simulation."""

    def __init__(self, io: RobotIO | None = None, *, history_limit: int = 4096):
        if io is not None and getattr(io, "_write", True):
            raise RobotError("ShadowBackend refuses writable RobotIO (allow_write must be False)")
        self.io = io
        self.cell = WetCell()
        self.reference = WetCell()
        sides = [self.cell.jmap.side(s) for s in ("left", "right")]
        self._pos = np.stack([np.r_[a.arm.qpos, a.hand.qpos] for a in sides])
        self._vel = np.stack([np.r_[a.arm.qvel, a.hand.qvel] for a in sides])
        self.history: deque[ShadowResidual] = deque(maxlen=max(64, int(history_limit)))
        self.samples = 0
        self.estop_events = 0
        self.last_state: JointState | None = None

    @staticmethod
    def _forbid(*_args, **_kwargs):
        raise RobotError("ShadowBackend is strictly read-only; actuation writes are forbidden")

    # Explicitly implement & block every write/command method of RobotBackend protocol.
    steer = _forbid
    submit = _forbid
    commit_candidate = _forbid
    send_target = _forbid
    enable = _forbid
    external_target = _forbid

    def _apply_kinematics(self, cell: WetCell, q: np.ndarray, dq: np.ndarray):
        cell.d.qpos[self._pos] = q
        cell.d.qvel[self._vel] = dq
        mj.mj_forward(cell.m, cell.d)

    def ingest_state(
        self, observed: JointState, *, reference_q: np.ndarray | None = None
    ) -> ShadowResidual:
        """Mirror an observed JointState into the digital twin and measure sim-to-real residual."""
        self._apply_kinematics(self.cell, observed.q, observed.dq)
        if reference_q is not None:
            ref_q = np.asarray(reference_q, dtype=np.float64)
            if ref_q.shape != (2, 29):
                raise ValueError("reference_q must have shape (2, 29)")
            self._apply_kinematics(self.reference, ref_q, np.zeros_like(ref_q))
        else:
            self.reference.drive()
            ref_q = self.reference.d.qpos[self._pos]

        diff_deg = np.degrees(observed.q - ref_q)
        q_rms_deg = float(np.sqrt(np.mean(diff_deg**2)))
        q_max_deg = float(np.max(np.abs(diff_deg)))
        r_err = float(np.linalg.norm(self.cell.tcp - self.reference.tcp))
        l_err = float(
            np.linalg.norm(
                self.cell.wbc.pose(self.cell, "left")[:3]
                - self.reference.wbc.pose(self.reference, "left")[:3]
            )
        )
        age_ms = max(0.0, (monotonic_ns() - observed.stamp_ns) / 1e6)
        residual = ShadowResidual(
            seq=observed.seq,
            stamp_ns=observed.stamp_ns,
            age_ms=age_ms,
            q_rms_deg=q_rms_deg,
            q_max_deg=q_max_deg,
            right_tcp_err_mm=r_err,
            left_tcp_err_mm=l_err,
            estop=observed.estop,
            enabled=observed.enabled,
        )
        self.last_state = observed
        self.samples += 1
        if observed.estop:
            self.estop_events += 1
        self.history.append(residual)
        return residual

    def poll_once(self, *, reference_q: np.ndarray | None = None) -> ShadowResidual:
        """Read one state frame from read-only RobotIO and update digital twin residuals."""
        if self.io is None:
            raise RobotError("No RobotIO attached to ShadowBackend")
        if getattr(self.io, "_write", True):
            raise RobotError("ShadowBackend detected allow_write=True; aborting")
        state = self.io.read()
        return self.ingest_state(state, reference_q=reference_q)

    def summary(self) -> dict:
        if not self.history:
            return {"samples": 0, "read_only": True}
        q_rms = [r.q_rms_deg for r in self.history]
        r_tcp = [r.right_tcp_err_mm for r in self.history]
        l_tcp = [r.left_tcp_err_mm for r in self.history]
        ages = [r.age_ms for r in self.history]
        return {
            "read_only": True,
            "samples": self.samples,
            "retained": len(self.history),
            "estop_events": self.estop_events,
            "q_rms_p95_deg": round(float(np.percentile(q_rms, 95)), 4),
            "right_tcp_p95_mm": round(float(np.percentile(r_tcp, 95)), 4),
            "left_tcp_p95_mm": round(float(np.percentile(l_tcp, 95)), 4),
            "age_p95_ms": round(float(np.percentile(ages, 95)), 3),
        }

    def latest(self):
        return self.cell.snapshot()

    def close(self):
        self.cell.close()
        self.reference.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
