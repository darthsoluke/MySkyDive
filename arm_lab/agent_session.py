"""One sensor snapshot per decision. History commits only after execution."""

import base64
import time
from io import BytesIO
from uuid import uuid4

from articulated import DRAWER
from attempt_ledger import AttemptLedger
from observation import thaw
from perception_mode import PerceptionMode
from physical_context import hidden_ids, model_state, redact
from PIL import Image


class Session:
    def __init__(
        self, prompt, provider, view, closed, model=None, *, epoch=0, world_model=None, mode=None
    ):
        self.session_id = uuid4().hex
        self.epoch = epoch
        self.observation_seq = 0
        self.prompt = prompt
        self.provider = provider
        self.model = model
        self.voice = False
        self.world_model = world_model
        self.perception_mode = mode or getattr(view.cell, "perception_mode", PerceptionMode.SIM_TRUTH)
        self.selected = view.selected
        self.interjection = None
        self.closed = closed
        self.steps = []
        self.ledger = AttemptLedger()
        self.start_dex = self.observation(view.cell)["dex"]
        self.start_body = view.cell.state()["body"]
        self.start = time.monotonic()

    @staticmethod
    def observation(cell):
        state = cell.state().copy()
        state["dex"] = state["dex"].copy()
        dex = state["dex"]
        if not dex["mode"]:
            state["bench_parking"] = cell.bench_parking()
        if dex["mode"] == "puzzle":
            # The assistant can see the current state, never the setup sequence.
            dex.pop("history")
            dex.pop("events")
            dex.update(cell.cube_forecast())
        return model_state(state)

    def request(self, view, history, head=None):
        buf = BytesIO()
        if self.voice:
            if head is None:
                raise ValueError("没有可用的机器人视角")
            image = Image.fromarray(head).convert("RGB")
            image.save(buf, "JPEG", quality=82)
        elif self.closed:
            # Compact crisp frame cuts closed-loop upload & vision token latency by ~45%.
            image = Image.fromarray(view.rgba).convert("RGB").resize((768, 480))
            image.save(buf, "JPEG", quality=78)
        else:
            image = Image.fromarray(view.rgba).convert("RGB").resize((1008, 630))
            image.save(buf, "JPEG", quality=86)
        catalog = view.catalog()
        raw_state = view.cell.state()
        hidden = hidden_ids(raw_state, catalog.values())
        state = self.observation(view.cell)
        robot_frame = getattr(getattr(view.cell, "frame", None), "robot", None)
        for field in ("nearby_geometry", "active_contacts"):
            if field not in state:
                if field in raw_state:
                    state[field] = thaw(raw_state[field])
                elif robot_frame is not None and field in robot_frame:
                    state[field] = thaw(robot_frame[field])
        relevant = {
            self.selected,
            state["held"],
            "station_a",
            "station_b",
            "station_c",
            "pen",
            "puzzle",
            "shirt",
        }
        for step in self.steps[-3:]:
            relevant.update((step["action"].get("object"), step["action"].get("target")))
        objects = []
        for key, o in catalog.items():
            if key in hidden:continue
            if key==DRAWER and DRAWER in state.get('mechanisms',{}):o={**o,'mechanism':state['mechanisms'][DRAWER]}
            if o.get("physical"):
                objects.append(o)
                continue
            if (
                state["dex"]["mode"]
                and key not in relevant
                and o["name"] not in self.prompt
                and not key.startswith("g1")
            ):
                objects.append({"id": key, "name": o["name"]})
                continue
            if (
                key in relevant
                or o["name"] in self.prompt
                or key in view.cell.bodies
                or o["state"] != "就绪"
            ):
                objects.append(o)
            else:
                objects.append({k: o[k] for k in ("id", "name", "role")})
        if self.perception_mode == PerceptionMode.SIM_VISION:
            # Strip ALL simulator ground-truth coordinates; expose only ego WorldModel beliefs.
            objects = [
                {k: o[k] for k in ("id", "name", "role") if k in o}
                for key, o in catalog.items()
                if key not in hidden
            ]
            state.pop("bench_parking", None)
            state.pop("nearby_geometry", None)
            state["perception_mode"] = "SIM_VISION"
            if self.world_model is not None:
                state["world_model"] = self.world_model.export_context()
        self.observation_seq += 1
        observed = {
            "seq": view.cell.frame.seq,
            "active_action": dict(view.cell.frame.execution.active_action or {}),
            "phase": view.cell.frame.execution.state,
            "held": state["held"],
            "owners": list(view.cell.frame.grasp.owners),
            "grasp_revision": view.cell.frame.grasp.revision,
            "transfer_phase": view.cell.frame.grasp.transfer_phase,
            "contacts": view.cell.frame.grasp.contacts,
            "stable": view.cell.frame.grasp.stable,
            "route_index": view.cell.frame.execution.route_index,
            "progress": view.cell.frame.execution.progress,
            "measurement_version": len(state["results"]),
        }
        for field in ("nearby_geometry", "active_contacts"):
            if field in state:
                observed[field] = state[field]
        payload = {
            "op": "plan",
            "events": True,
            "interjection": self.interjection,
            "observed": observed,
            "kind": "foreground",
            "session_id": self.session_id,
            "epoch": self.epoch,
            "observation_seq": self.observation_seq,
            "action_id": len(self.steps) + 1,
            "provider": self.provider,
            "model": self.model,
            "prompt": self.prompt,
            "selected": self.selected,
            "objects": objects,
            "state": state,
            "previous": history[-6:],
            "effort": "low" if state["dex"]["mode"] else "none",
            "width": image.width,
            "height": image.height,
            "jpeg": base64.b64encode(buf.getvalue()).decode("ascii"),
        }
        if self.closed:
            ledger_summary = self.ledger.summary()
            if ledger_summary["attempts"]:
                state["attempt_ledger"] = ledger_summary
            payload["feedback"] = {
                "step": len(self.steps) + 1,
                "start_dex": self.start_dex,
                "start_body": self.start_body,
                "steps": self.steps,
                "last_action": self.steps[-1]["action"] if self.steps else None,
                "attempt_ledger": ledger_summary,
            }
        if hidden:
            for k in (
                "objects",
                "observed",
                "state",
                "previous",
                "selected",
                "feedback",
                "interjection",
            ):
                if k in payload:
                    payload[k] = redact(payload[k], hidden)
            for container in (payload.get("state"), payload.get("observed")):
                if isinstance(container, dict):
                    for field in ("nearby_geometry", "active_contacts"):
                        if isinstance(container.get(field), list):
                            container[field] = [
                                item
                                for item in container[field]
                                if item != {} and item is not None
                            ]
        return payload

    def record(self, cell, run):
        outcome = {"ok": False, "status": run["state"]["status"]}
        for event in run["events"]:
            if event["kind"] != "action_finished":
                continue
            detail = event["detail"]
            state = detail["state"]
            current = state["dex"]
            outcome = {
                "ok": True,
                "status": "已完成",
                "held": state["held"],
                "tcp": state["tcp_mm"],
                "base": state["base_center_mm"],
                "results": state["results"][detail["start_reading"] :],
            }
            if state.get("contact_result") and state["contact_result"].get("op")==detail["action"]["op"]:
                outcome["contact_result"]=model_state(state)["contact_result"]
            if state["route_mm"]:
                outcome["route_mm"] = state["route_mm"]
            if detail["action"]["op"] == "handoff":
                outcome["handoff"] = state["handoff"]
            if state.get("finger_push_mm"):
                outcome["pushed"] = state["finger_push_mm"]
            if current["mode"] == "pen":
                outcome.update(roll_deg=current["accumulated_deg"], lost=current["lost"])
            elif current["mode"] == "puzzle":
                outcome.update(solved=current["is_solved"], facelets=current["facelets"])
            self.steps.append({"action": detail["action"], "outcome": outcome})
            self.ledger.record(
                detail["action"],
                outcome,
                active_contacts=state.get("active_contacts"),
            )
        if not any(e["kind"] == "action_finished" for e in run["events"]) and run.get("action"):
            self.ledger.record(
                run["action"],
                outcome,
                active_contacts=run["state"].get("active_contacts"),
            )
        return outcome

    def history(self):
        return {
            "prompt": self.prompt,
            "plan": [s["action"] for s in self.steps],
            "outcome": self.steps[-1]["outcome"] if self.steps else {},
        }
