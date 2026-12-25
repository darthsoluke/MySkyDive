"""Position feedback from calibrated optical frames only. Board dimensions in mm."""

import numpy as np

TARGET = "tracking_tray"
OFFSETS = np.array([[-35, -27], [35, -27], [35, 27], [-35, 27]])
CELLS = np.array([[(x - 2.5) * 2.75, (2.5 - y) * 2.75, 0] for y in range(6) for x in range(6)])
SEARCH = np.array(
    sorted(
        [[x, y, 0] for x in (0, -0.5, 0.5, -1, 1) for y in (0, -0.5, 0.5, -1, 1)],
        key=lambda p: np.linalg.norm(p),
    )
)


class VisualServo:
    def __init__(self):
        import cv2

        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.previous = None
        self.ids = ()

    def detect(self, frame):
        # At VGA a bit covers ~1.2 pixels. Rectify the 6x6 cell centres
        # on the depth-measured plane of each dark contour. The slide
        # constrains board axes, never its translation.
        import cv2

        cam = frame.cameras["head"]
        image = frame.rgba["head"]
        dark = cv2.inRange(image, (0, 0, 0, 255), (14, 14, 14, 255))
        found = {}
        for contour in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            _, _, w, h = cv2.boundingRect(contour)
            if not (5 <= w <= 20 and 5 <= h <= 20):
                continue
            uv = contour[:, 0]
            z = frame.depth[uv[:, 1], uv[:, 0]]
            if not frame.valid[uv[:, 1], uv[:, 0]].all():
                continue
            pts = cam.unproject(uv, z) * 1000
            span = np.ptp(pts, axis=0)
            if span[2] > 0.5 or min(span[:2]) < 11 or max(span[:2]) > 17:
                continue
            centre = (pts.min(0) + pts.max(0)) * 0.5
            uv, _ = cam.project((centre + SEARCH[:, None, :] + CELLS) * 0.001)
            i, j = np.rint(uv).astype(int).transpose(2, 0, 1)
            if i.min() < 0 or i.max() >= cam.width or j.min() < 0 or j.max() >= cam.height:
                continue
            cells = (dark[j, i] == 0).astype("u1").reshape(-1, 6, 6)
            border = cells.sum((1, 2)) - cells[:, 1:5, 1:5].sum((1, 2))
            for idx in np.flatnonzero(border <= 1):
                ok, code, rotation = self.dictionary.identify(cells[idx, 1:5, 1:5], 1.0)
                if ok and rotation == 0 and 0 <= code < 4:
                    point = centre.copy()
                    point[:2] -= OFFSETS[code]
                    point[2] -= 0.2
                    found[code] = point
                    break
        self.ids = tuple(sorted(found))
        return np.array(list(found.values()))

    def measure(self, frame):
        from action_constraints import TargetObservation

        data = self.detect(frame)
        good = len(data) >= 2
        pos = np.zeros(3)
        vel = np.zeros(3)
        frames = 0
        cov = np.zeros((3, 3))
        if good:
            pos = np.median(data, axis=0)
            good = np.max(abs(data - pos)) < 3
        if good:
            frames = 1
            cov = np.cov(data.T) / len(data) + np.diag([0.25, 0.25, 0.01])
            old = self.previous
            if old and old.valid and 0 < (dt := (frame.capture_ns - old.capture_ns) / 1e9) <= 0.1:
                alpha = dt / (dt + 0.05)
                vel = alpha * (pos - old.position_mm) / dt + (1 - alpha) * np.array(
                    old.velocity_mm_s
                )
                if old.revision == frame.revision and old.frame_seq + 1 == frame.frame_seq:
                    frames += old.valid_frames
        self.previous = TargetObservation(
            TARGET,
            frame.revision,
            frame.frame_seq,
            frame.capture_ns,
            tuple(pos),
            tuple(vel),
            valid=bool(good),
            support=bool(good),
            confidence=len(data) / 4 if good else 0.0,
            covariance=tuple(cov.flat),
            valid_frames=frames,
        )
        return self.previous


def advance(track, tcp, obs):
    """500 Hz bounded position loop. Only the local arm state and measured board enter."""
    dt = track.dt
    goal = np.array(obs.position_mm) + track.offset
    error = goal - tcp
    desired = 12 * error + 0.75 * np.array(obs.velocity_mm_s)
    desired /= max(1.0, np.linalg.norm(desired) / (200 * track.scale))
    acc = (desired - track.v[:3]) * 45
    acc /= max(1.0, np.linalg.norm(acc) / 1900)
    track.a[:3] += np.clip(acc - track.a[:3], -180000 * dt, 180000 * dt)
    track.v[:3] += track.a[:3] * dt
    track.x[:3] += track.v[:3] * dt
    track.goal[:3] = goal
    return track.x
