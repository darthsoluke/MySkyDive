"""MSD v1 simulation driver. Each observation advances one MuJoCo tick."""

import json
import sys
from time import monotonic_ns

import numpy as np
from robot_io import MAX_LINE, JointState, JointTarget
from wet_cell import WetCell


class Twin:
    def __init__(self):
        self.cell = WetCell()
        m = self.cell.m
        for hand in self.cell.hands.values():
            hand.independent(True)
        actuator = {joint: i for i, (joint, _) in enumerate(m.actuator_trnid)}
        rows = []
        for side, prefix in (("left", "aux_"), ("right", "")):
            arm = [actuator[m.joint(f"{prefix}q{i}").id] for i in range(1, 8)]
            first = m.actuator(f"{side}_thumb_CMC_FE_ctrl").id
            rows.append(arm + list(range(first, first + 22)))
        self.act = np.array(rows)
        joints = m.actuator_trnid[self.act, 0]
        self.pos = m.jnt_qposadr[joints]
        self.vel = m.jnt_dofadr[joints]
        self.seq = self.last = self.lease = 0

    def handle(self, req):
        op = req["op"]
        now = monotonic_ns()
        if req["v"] != 1 or now >= req["deadline_ns"] or (self.lease and now >= self.lease):
            raise ValueError("Expired or incompatible request")
        reply = {"v": 1, "id": req["id"]}
        d = self.cell.d
        if op == "read":
            self.cell.drive()
            self.seq += 1
            state = JointState(
                self.seq,
                monotonic_ns(),
                d.qpos[self.pos],
                d.qvel[self.vel],
                enabled=bool(self.lease),
            )
            return dict(reply, op="state", **state.as_dict())
        accepted = False
        if op in ("enable", "heartbeat"):
            accepted = bool(
                self.seq and (op == "enable") == (not self.lease) and now < req["lease_until_ns"]
            )
            if accepted:
                self.lease = req["lease_until_ns"]
        elif op == "target":
            goal = JointTarget(req["target_seq"], req["target_stamp_ns"], req["q"])
            reply["target_seq"] = goal.seq
            accepted = bool(
                self.lease
                and goal.seq > self.last
                and req["state_seq"] == self.seq
                and goal.stamp_ns <= now
                and monotonic_ns() < min(self.lease, req["deadline_ns"])
            )
            if accepted:
                d.ctrl[self.act] = goal.q
                self.last = goal.seq
        elif op == "estop":
            self.lease = 0
            accepted = True
        reply["for"] = op
        return dict(reply, op="ack", accepted=accepted, stamp_ns=monotonic_ns())


if __name__ == "__main__":
    twin = Twin()
    while line := sys.stdin.buffer.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE or not line.endswith(b"\n"):
            break
        request = json.loads(line)
        answer = twin.handle(request)
        print(json.dumps(answer, allow_nan=False, separators=(",", ":")), flush=True)
        if request["op"] == "estop":
            break
