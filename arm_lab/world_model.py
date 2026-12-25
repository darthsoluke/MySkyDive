"""Persistent 3D semantic world model and scene relation graph."""

from dataclasses import dataclass, replace
from time import monotonic_ns

import numpy as np
from articulated import DRAWER
from vision_perception import VisionDetector, VisualDetection


@dataclass(frozen=True, slots=True)
class TrackedObject:
    track_id: str
    label: str
    pose_mm: tuple[float, float, float]
    covariance_mm2: tuple[float, float, float]
    confidence: float
    last_seen_seq: int
    last_seen_ns: int
    visibility: str = "visible"  # visible | occluded | held | missing | remembered
    contained_in: str | None = None
    supported_by: str | None = None
    held_by: str | None = None

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "pose_mm": [round(v, 2) for v in self.pose_mm],
            "uncertainty_mm": [round(float(np.sqrt(max(0.0, v))), 2) for v in self.covariance_mm2],
            "confidence": round(self.confidence, 3),
            "visibility": self.visibility,
            "contained_in": self.contained_in,
            "supported_by": self.supported_by,
            "held_by": self.held_by,
            "last_seen_seq": self.last_seen_seq,
        }


class WorldModel:
    """Maintains 3D object tracks, uncertainty, occlusion permanence, and relations.

    Consumes ONLY first-person RGB-D detections + proprioception/tactile grasp state.
    Never reads simulator ground-truth body.xpos.
    """

    def __init__(self, detector: VisionDetector | None = None):
        self.detector = detector or VisionDetector()
        self.tracks: dict[str, TrackedObject] = {}
        self.mechanisms: dict[str, dict] = {}
        self.revision = 0
        self._next_id = 1

    def _alloc_id(self, label: str) -> str:
        tid = f"trk_{label}_{self._next_id}"
        self._next_id += 1
        return tid

    def _infer_relation(self, label: str, pose_mm: tuple[float, float, float]):
        x, y, z = pose_mm
        # Spatial containment inside dry-station drawer bay or resting on bench/table.
        if -2950.0 <= x <= -2250.0 and -360.0 <= y <= 230.0 and -190.0 <= z <= -40.0:
            return DRAWER, DRAWER
        if x < -2200.0 and 80.0 <= z <= 260.0:
            return None, "counter"
        if -550.0 <= x <= 650.0 and -450.0 <= y <= 150.0 and -25.0 <= z <= 140.0:
            return None, "table"
        return None, None

    def ingest_frame(self, frame, *, proprioception: dict | None = None) -> list[VisualDetection]:
        # Propagate contained objects along passive mechanism kinematics before line-of-sight check.
        if proprioception:
            new_drawer = (proprioception.get("mechanisms") or {}).get(DRAWER)
            old_drawer = self.mechanisms.get(DRAWER)
            if new_drawer is not None and old_drawer is not None:
                dx = float(new_drawer.get("position_mm", 0.0)) - float(
                    old_drawer.get("position_mm", 0.0)
                )
                if abs(dx) > 0.5:
                    for label, trk in list(self.tracks.items()):
                        if trk.contained_in == DRAWER and trk.visibility != "held":
                            p = trk.pose_mm
                            self.tracks[label] = replace(trk, pose_mm=(p[0] + dx, p[1], p[2]))

        detections = self.detector.detect(frame)
        seen_labels: set[str] = set()
        now_ns = int(getattr(frame, "capture_ns", monotonic_ns()))
        seq = int(getattr(frame, "frame_seq", 0))

        for det in detections:
            seen_labels.add(det.label)
            existing = self.tracks.get(det.label)
            contained_in, supported_by = self._infer_relation(det.label, det.pose_mm)
            if existing is None:
                self.tracks[det.label] = TrackedObject(
                    track_id=self._alloc_id(det.label),
                    label=det.label,
                    pose_mm=det.pose_mm,
                    covariance_mm2=det.covariance_mm2,
                    confidence=det.confidence,
                    last_seen_seq=seq,
                    last_seen_ns=now_ns,
                    visibility="visible",
                    contained_in=contained_in,
                    supported_by=supported_by,
                    held_by=None,
                )
            else:
                old_p = np.asarray(existing.pose_mm, float)
                new_p = np.asarray(det.pose_mm, float)
                jump = float(np.linalg.norm(new_p - old_p))
                if jump > 40.0 or existing.visibility in ("missing", "remembered", "occluded"):
                    # Object relocated or freshly re-acquired after occlusion: snap to fresh visual pose.
                    fused_p = new_p
                    fused_var = np.asarray(det.covariance_mm2, float)
                else:
                    # Inverse-variance Kalman measurement update.
                    v0 = np.maximum(np.asarray(existing.covariance_mm2, float), 1.0)
                    v1 = np.maximum(np.asarray(det.covariance_mm2, float), 1.0)
                    inv = 1.0 / v0 + 1.0 / v1
                    fused_p = (old_p / v0 + new_p / v1) / inv
                    fused_var = np.maximum(1.0 / inv, 1.0)
                self.tracks[det.label] = replace(
                    existing,
                    pose_mm=(float(fused_p[0]), float(fused_p[1]), float(fused_p[2])),
                    covariance_mm2=(float(fused_var[0]), float(fused_var[1]), float(fused_var[2])),
                    confidence=min(0.99, max(det.confidence, existing.confidence * 0.7 + 0.3)),
                    last_seen_seq=seq,
                    last_seen_ns=now_ns,
                    visibility="visible",
                    contained_in=contained_in,
                    supported_by=supported_by,
                    held_by=None,
                )

        # Evaluate occlusion permanence vs clear-empty relocation for unseen tracks.
        drawer_pos = None
        if proprioception and DRAWER in (proprioception.get("mechanisms") or {}):
            drawer_pos = float(proprioception["mechanisms"][DRAWER].get("position_mm", 0.0))
        elif DRAWER in self.mechanisms:
            drawer_pos = float(self.mechanisms[DRAWER].get("position_mm", 0.0))

        for label, trk in list(self.tracks.items()):
            if label in seen_labels or trk.visibility == "held":
                continue
            if trk.contained_in == DRAWER and drawer_pos is not None and drawer_pos < 60.0:
                self.tracks[label] = replace(
                    trk,
                    visibility="occluded",
                    confidence=max(0.35, trk.confidence * 0.995),
                )
                continue
            los = self.detector.line_of_sight(frame, trk.pose_mm)
            if los == "occluded":
                self.tracks[label] = replace(
                    trk,
                    visibility="occluded",
                    confidence=max(0.35, trk.confidence * 0.995),
                )
            elif los == "clear_empty":
                # We looked straight at where the object used to be and saw through it!
                self.tracks[label] = replace(
                    trk,
                    visibility="missing",
                    confidence=max(0.05, trk.confidence * 0.4),
                    contained_in=None,
                    supported_by=None,
                )
            elif trk.visibility == "visible":
                self.tracks[label] = replace(trk, visibility="remembered")

        # Fuse proprioception + real 5-finger tactile hold state (no world truth).
        if proprioception:
            self.ingest_proprioception(proprioception, now_ns=now_ns, seq=seq)

        self.revision += 1
        return detections

    def ingest_proprioception(self, prop: dict, *, now_ns: int | None = None, seq: int = 0):
        """Update held-object belief from joint encoders + real tactile sensors only."""
        now_ns = monotonic_ns() if now_ns is None else now_ns
        held = prop.get("held")
        owners = tuple(prop.get("owners") or ())
        side = owners[0] if owners else ("right" if held else None)
        tcp = prop.get("left_tcp_mm") if side == "left" else prop.get("tcp_mm")
        for label, trk in list(self.tracks.items()):
            if trk.held_by and label != held:
                self.tracks[label] = replace(trk, held_by=None, visibility="remembered")
        if held and tcp is not None:
            pose = (float(tcp[0]), float(tcp[1]), float(tcp[2]))
            existing = self.tracks.get(held)
            if existing is None:
                self.tracks[held] = TrackedObject(
                    track_id=self._alloc_id(held),
                    label=held,
                    pose_mm=pose,
                    covariance_mm2=(9.0, 9.0, 9.0),
                    confidence=0.95,
                    last_seen_seq=seq,
                    last_seen_ns=now_ns,
                    visibility="held",
                    contained_in=None,
                    supported_by=None,
                    held_by=side,
                )
            else:
                self.tracks[held] = replace(
                    existing,
                    pose_mm=pose,
                    covariance_mm2=(9.0, 9.0, 9.0),
                    confidence=0.98,
                    last_seen_seq=seq,
                    last_seen_ns=now_ns,
                    visibility="held",
                    contained_in=None,
                    supported_by=None,
                    held_by=side,
                )
        for key, mech in (prop.get("mechanisms") or {}).items():
            self.mechanisms[key] = {
                k: v for k, v in mech.items() if k != "contents"
            }

    def upsert_memory(self, track: TrackedObject):
        self.tracks[track.label] = track
        self.revision += 1

    def ingest_grounded_point(
        self,
        label: str,
        grounded,
        *,
        contained_in: str | None = None,
        supported_by: str | None = None,
        now_ns: int | None = None,
    ) -> TrackedObject:
        """Record an open-vocabulary pure-RGB-D grounded 3D point (zero ground truth)."""
        now_ns = monotonic_ns() if now_ns is None else now_ns
        existing = self.tracks.get(label)
        bmin = np.asarray(grounded.bbox_min_mm, dtype=float)
        bmax = np.asarray(grounded.bbox_max_mm, dtype=float)
        span = np.maximum(bmax - bmin, 4.0)
        cov = tuple(float((0.25 * s) ** 2 + 4.0) for s in span)
        inferred_c, inferred_s = self._infer_relation(label, grounded.point_mm)
        c_rel = contained_in if contained_in is not None else inferred_c
        s_rel = supported_by if supported_by is not None else inferred_s
        trk = TrackedObject(
            track_id=existing.track_id if existing is not None else self._alloc_id(label),
            label=label,
            pose_mm=grounded.point_mm,
            covariance_mm2=cov,
            confidence=float(grounded.confidence),
            last_seen_seq=int(grounded.frame_seq),
            last_seen_ns=now_ns,
            visibility="visible",
            contained_in=c_rel,
            supported_by=s_rel,
            held_by=None,
        )
        self.tracks[label] = trk
        self.revision += 1
        return trk

    def get(self, label: str) -> TrackedObject | None:
        return self.tracks.get(label)

    def pose_of(self, label: str, *, require_visible: bool = False) -> tuple[float, float, float]:
        trk = self.tracks.get(label)
        if trk is None:
            raise ValueError(f"SIM_VISION: 未观测到目标 {label}")
        if require_visible and trk.visibility not in ("visible", "held"):
            raise ValueError(f"SIM_VISION: 目标 {label} 当前不可见 ({trk.visibility})")
        return trk.pose_mm

    def export_context(self) -> dict:
        """Zero-truth structured belief export for System 1 & System 2."""
        return {
            "perception_mode": "SIM_VISION",
            "world_model_revision": self.revision,
            "tracked_objects": [trk.as_dict() for trk in self.tracks.values()],
            "relations": [
                {
                    "object": trk.label,
                    "contained_in": trk.contained_in,
                    "supported_by": trk.supported_by,
                    "held_by": trk.held_by,
                    "visibility": trk.visibility,
                }
                for trk in self.tracks.values()
                if trk.contained_in or trk.supported_by or trk.held_by
            ],
        }
