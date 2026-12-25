"""Synchronized multimodal demonstration recorder (.npz + JSON manifest)."""

import json
from pathlib import Path
from time import monotonic_ns

import numpy as np


class DemoRecorder:
    """Captures calibrated timestamps, 58-DOF joints, 5-finger tactile, wrist FT, and actions."""

    def __init__(self, task: str, *, seed: int = 0, domain_params: dict | None = None):
        self.task = task
        self.seed = int(seed)
        self.domain_params = dict(domain_params or {})
        self.stamps_ns: list[int] = []
        self.seqs: list[int] = []
        self.q_ctrl: list[np.ndarray] = []
        self.q_pos: list[np.ndarray] = []
        self.tcp_right: list[np.ndarray] = []
        self.tcp_left: list[np.ndarray] = []
        self.tactile_right: list[np.ndarray] = []
        self.tactile_left: list[np.ndarray] = []
        self.wrist_right: list[np.ndarray] = []
        self.wrist_left: list[np.ndarray] = []
        self.actions: list[dict] = []
        self.head_frames: list[np.ndarray] = []
        self.calibration_id: str | None = None

    def capture_cell(self, cell, *, action: dict | None = None, sensor_frame=None):
        now = monotonic_ns()
        if self.stamps_ns and now <= self.stamps_ns[-1]:
            now = self.stamps_ns[-1] + 1
        self.stamps_ns.append(now)
        self.seqs.append(int(cell.seq))
        self.q_ctrl.append(cell.d.ctrl.copy())
        sides = [cell.jmap.side(s) for s in ("left", "right")]
        qpos_idx = np.concatenate([np.r_[a.arm.qpos, a.hand.qpos] for a in sides])
        self.q_pos.append(cell.d.qpos[qpos_idx].copy())
        self.tcp_right.append(cell.tcp.copy())
        self.tcp_left.append(cell.wbc.pose(cell, "left")[:3].copy())
        self.tactile_right.append(cell.touch["right"].force.copy())
        self.tactile_left.append(cell.touch["left"].force.copy())
        self.wrist_right.append(cell.touch["right"].wrench.copy())
        self.wrist_left.append(cell.touch["left"].wrench.copy())
        self.actions.append(dict(action or {}))
        if sensor_frame is not None:
            self.calibration_id = sensor_frame.calibration_id
            # Downsample head RGB lightly for compact dataset storage.
            rgb = sensor_frame.rgba["head"][::4, ::4, :3].copy()
            self.head_frames.append(rgb)

    def save(self, out_dir: str | Path, *, success: bool, metadata: dict | None = None) -> Path:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        arrays = {
            "stamps_ns": np.asarray(self.stamps_ns, dtype=np.int64),
            "seqs": np.asarray(self.seqs, dtype=np.int64),
            "q_ctrl": np.asarray(self.q_ctrl, dtype=np.float64),
            "q_pos": np.asarray(self.q_pos, dtype=np.float64),
            "tcp_right_mm": np.asarray(self.tcp_right, dtype=np.float64),
            "tcp_left_mm": np.asarray(self.tcp_left, dtype=np.float64),
            "tactile_right_n": np.asarray(self.tactile_right, dtype=np.float64),
            "tactile_left_n": np.asarray(self.tactile_left, dtype=np.float64),
            "wrist_right_ft": np.asarray(self.wrist_right, dtype=np.float64),
            "wrist_left_ft": np.asarray(self.wrist_left, dtype=np.float64),
        }
        if self.head_frames:
            arrays["head_rgb_small"] = np.asarray(self.head_frames, dtype=np.uint8)
        np.savez_compressed(root / "trajectory.npz", **arrays)
        manifest = {
            "schema_version": 1,
            "task": self.task,
            "seed": self.seed,
            "success": bool(success),
            "steps": len(self.stamps_ns),
            "calibration_id": self.calibration_id,
            "domain_params": self.domain_params,
            "actions": self.actions,
            "metadata": dict(metadata or {}),
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return root


def load_episode(episode_dir: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    root = Path(episode_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    with np.load(root / "trajectory.npz") as npz:
        data = {k: npz[k].copy() for k in npz.files}
    stamps = data["stamps_ns"]
    if len(stamps) > 1 and not np.all(np.diff(stamps) > 0):
        raise ValueError("Episode timestamps are not strictly monotonic")
    if len(stamps) != manifest["steps"]:
        raise ValueError("Manifest step count does not match trajectory.npz")
    return manifest, data
