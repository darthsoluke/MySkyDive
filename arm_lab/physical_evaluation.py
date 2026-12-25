"""Paired MuJoCo evaluation. Only the model specification varies at construction."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from articulated import CART, DOOR, DRAWER
from mechanism_observer import support_force, weight
from wet_cell import WetCell

SCENARIOS = json.loads(
    Path(__file__).with_name("evaluation_scenarios.json").read_text()
)
TASKS = {
    "drawer": ("slide", DRAWER),
    "retrieve": ("slide", DRAWER),
    "door": ("rotate", DOOR),
    "button": ("apply_wrench", "button"),
    "dial": ("rotate", "dial"),
    "trolley": ("slide", CART),
    "tool": ("tool_use", "marker"),
}


class Trial(WetCell):
    def __init__(self, row):
        self.row = row
        super().__init__()

    def visible(self):
        # Vertical inspection image over the drawer. The opaque leading strip
        # masks the rear of the opening. Require the object's centre in view.
        counter = self.d.geom("counter")
        lip = (
            counter.xpos[0] * 1000
            + self.m.geom("counter").size[0] * 1000
            + self.row["occlusion_mm"]
        )
        return [
            k
            for k in self.state()["mechanisms"][DRAWER]["contents"]
            if self.position(k)[0] > lip
        ]

    def load_model(self):
        r = self.row
        spec = mj.MjSpec.from_file(str(Path(__file__).with_name(self.model)))
        spec.body(DRAWER).pos[1] += r["drawer_y_mm"] * 0.001
        spec.geom("handle").pos[0] += r["handle_x_mm"] * 0.001
        pen = spec.body("marker")
        pen.pos[:2] += np.asarray(r["marker_xy_mm"]) * 0.001
        a = np.radians(r["marker_yaw_deg"]) * 0.5
        pen.quat[:] = [np.cos(a), 0, 0, np.sin(a)]
        for name in ("marker_grip", "bottom"):
            spec.geom(name).friction[0] *= r["friction"]
        spec.joint("drawer_x").damping *= r["rail"]
        spec.joint("door_z").damping *= r["hinge"]
        spec.joint("button_z").stiffness *= r["spring"]
        spec.joint("dial_z").frictionloss *= r["dial"]
        return spec.compile()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def trial(row, negative):
    task = row["task"]
    op, key = TASKS[task]
    result = {"negative": negative, "ok": False, "evidence": []}
    c = Trial(row)

    def execute(op, key, miss=False, **args):
        if miss:
            args["offset_mm"] = row["miss_mm"]
        c.start([{"op": op, "object": key, **args}])
        watch = c.mechanisms
        joint = {
            "drawer": watch.drawer,
            "retrieve": watch.drawer,
            "door": watch.door,
            "dial": watch.dial,
            "trolley": watch.travel,
        }.get(task)
        maximum = 0.0
        for _ in range(20000):
            if not c.busy:
                break
            c.step_control()
            if miss and joint is not None:
                maximum = max(maximum, abs(float(joint.qpos[0])))
        if miss:
            result["max_excursion_si"] = maximum
            require(
                maximum < (1e-6 if task in ("door", "dial") else 0.001),
                "transient false actuation",
            )
        require(
            not c.busy and not c.world.carried and not c.m.neq, "timeout or binding"
        )
        proof = c.primitive.last.copy()
        result["evidence"].append(proof)
        if miss:
            require(
                c.error and c.primitive.stage == "LostContact" and not proof["peak_n"],
                c.error or "miss succeeded",
            )
        else:
            require(not c.error, c.error)
            if op in ("slide", "rotate", "apply_wrench", "tool_use"):
                require(proof["peak_n"] > 0, "missing contact")
        return proof

    try:
        x, y, yaw = row["park"]
        c.start([{"op": "body", "x": x, "y": y, "yaw": yaw, "duration": 0.5}])
        for _ in range(700):
            if not c.busy:
                break
            c.step_control()
        require(not c.busy and not c.error, c.error or "parking")
        if task in ("retrieve", "tool"):
            require(not c.visible(), "closed drawer exposed")
        if task == "tool":
            execute("slide", DRAWER)
            execute("inspect", DRAWER)
            require("marker" in c.visible(), "tool occluded")
            execute("pick", "marker")
        proof = execute(
            op, key, negative, **({"target": "button"} if task == "tool" else {})
        )
        m = c.mechanisms
        state = m.state()
        v = state["button" if task == "tool" else key]
        result["response"] = v
        if task in ("drawer", "retrieve"):
            if negative:
                require(abs(v["position_mm"]) < 1, "false slide")
            else:
                require(v["position_mm"] >= 250, "drawer travel")
                if task == "retrieve":
                    obs = execute("inspect", DRAWER)
                    require(
                        "marker" in obs["contents"] and "marker" in c.visible(),
                        "occluded",
                    )
                    execute("pick", "marker")
                    require(c.held == "marker" and c.grasp().stable, "grasp")
                    execute("place", "marker")
                    require(
                        not c.held
                        and support_force(c, "counter", "marker")
                        >= 0.95 * weight(c, "marker"),
                        "table",
                    )
                execute("slide", DRAWER, action="close")
                result["closed_mm"] = m.state()[DRAWER]["position_mm"]
                require(abs(result["closed_mm"]) <= 1, "close")
        elif task == "door":
            if negative:
                require(abs(m.door.qpos[0]) <= 1e-6, "false opening")
            else:
                require(v["angle_deg"] >= 18, "door travel")
                execute("rotate", DOOR, action="close")
                require(abs(m.door.qpos[0]) < 0.001, "door close")
        elif task == "dial":
            require(
                abs(m.dial.qpos[0]) <= 1e-6
                if negative
                else abs(v["angle_deg"] - 78) <= 3,
                "angle",
            )
        elif task == "trolley":
            require(
                abs(v["position_mm"]) < 1
                if negative
                else abs(v["position_mm"] - 150) <= 20 and v["rolling_consistent"],
                "travel",
            )
        else:
            require(m.activations == int(not negative) and not m.pressed, "button")
            if task == "tool":
                require(
                    not proof["direct"]
                    and c.grasp().stable
                    and (negative or proof["stroke_mm"] >= 5),
                    "tool",
                )
        result["ok"] = True
    except ValueError as exc:
        result["error"] = str(exc)
    finally:
        c.close()
    return result


def pair(row):
    return {
        "id": row["id"],
        "params": row,
        "positive": trial(row, False),
        "negative": trial(row, True),
    }


def evaluate(rows=SCENARIOS, workers=6, output=None):
    report = {"cases": []}
    with ProcessPoolExecutor(
        max_workers=max(1, min(workers, os.cpu_count() or 1))
    ) as pool:
        for item in pool.map(pair, rows):
            report["cases"].append(item)
            print(
                item["id"],
                *[item[k].get("error", "ok") for k in ("positive", "negative")],
                flush=True,
            )
            report["success"] = sum(r["positive"]["ok"] for r in report["cases"])
            report["negative_failures"] = sum(
                not r["negative"]["ok"] for r in report["cases"]
            )
            if output:
                Path(output).write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
                )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", action="append")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--output", default="physical_results.json")
    args = p.parse_args()
    rows = [
        r
        for r in SCENARIOS
        if not args.case or r["id"] in args.case or r["task"] in args.case
    ]
    if not rows:
        p.error("empty selection")
    report = evaluate(rows, args.workers, args.output)
    raise SystemExit(
        int(report["success"] != len(rows) or report["negative_failures"] > 0)
    )
