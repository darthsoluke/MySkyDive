"""Visibility boundary shared by the two model transports. Never mutate simulator truth."""

from articulated import DRAWER
from observation import thaw


def visible(state):
    drawer = state.get("mechanisms", {}).get(DRAWER, {})
    return bool(state.get("drawer_inspected") and drawer.get("position_mm", 0) >= 240)


def hidden_ids(state, objects=()):
    if visible(state):
        return set()
    drawer = state.get("mechanisms", {}).get(DRAWER, {})
    hidden = set(drawer.get("contents", ()))
    # During sliding or settling an item may temporarily lose floor contact.
    centre = next(
        (o.get("position_mm") for o in objects if o.get("id") == DRAWER), None
    )
    if centre:
        for o in objects:
            if o.get("kind") == "free" and "position_mm" in o:
                x, y, z = o["position_mm"]
                if (
                    centre[0] - 335 < x < centre[0]
                    and abs(y - centre[1]) < 290
                    and -180 < z < 85
                ):
                    hidden.add(o["id"])
    return hidden


def redact(value, hidden):
    if isinstance(value, dict):
        if any(
            value.get(k) in hidden
            for k in ("object", "target", "id", "target_id")
            if isinstance(value.get(k), str)
        ):
            return {}
        return {k: redact(v, hidden) for k, v in value.items() if k not in hidden}
    if isinstance(value, (tuple, list)):
        return [
            redact(v, hidden)
            for v in value
            if not isinstance(v, str) or v not in hidden
        ]
    if isinstance(value, str) and any(key in value for key in hidden):
        return None
    return value


def model_state(raw, hidden=None):
    if hidden is None:
        hidden = hidden_ids(raw)
    state = thaw(raw)
    if "mechanisms" in state:
        state["mechanisms"] = thaw(state["mechanisms"])
    if not visible(state):
        drawer = state.get("mechanisms", {}).get(DRAWER)
        if drawer is not None:
            drawer.pop("contents", None)
            drawer["needs_inspection"] = True
    return redact(state, hidden) if hidden else state


def summary(raw, objects):
    hidden = hidden_ids(raw, objects)
    info = model_state(
        {
            k: raw[k]
            for k in (
                "mechanisms",
                "mechanism_revision",
                "contact_revision",
                "primitive",
                "contact_result",
                "support",
                "drawer_inspected",
            )
            if k in raw
        },
        hidden,
    )
    info["visible_objects"] = [
        r["id"] for r in objects if r.get("physical") and r["id"] not in hidden
    ]
    return info
