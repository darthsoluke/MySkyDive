"""Live graph observations, in table coordinates."""

import numpy as np
from articulated import DRAWER


def weight(c, key):
    body = c.physical.entities[key].body_ids[0]
    return c.m.body_mass[body] * np.linalg.norm(c.m.opt.gravity)


def support_force(c, base, key):
    from contact_planner import CONTAINERS

    # Vertical friction on the rim or drawer side cannot authorize release.
    bottom = "bottom" if base == DRAWER else base if base in CONTAINERS else None
    return c.contacts.support_z(base, key, bottom)


def contains(c, base, key):
    if base == key or support_force(c, base, key) <= 0:
        return False
    entity = c.physical.entities[base]
    if base == DRAWER:
        g = c.d.geom("bottom")
        p = g.xmat.reshape(3, 3).T @ (c.position(key) * 0.001 - g.xpos)
        return bool((abs(p[:2]) < c.m.geom("bottom").size[:2]).all() and 0 < p[2] < 0.25)
    b = c.d.body(entity.body_ids[0])
    local = b.xmat.reshape(3, 3).T @ (c.position(key) * 0.001 - b.xpos)
    return bool(np.linalg.norm(local[:2]) < c.m.geom_size[entity.geom_ids[0], 0] and local[2] > 0)


def contents(c, base):
    return [k for k, e in c.physical.entities.items() if e.kind == "free" and contains(c, base, k)]


def load(c, key, side, part=None):
    total = np.zeros(3)
    hit = False
    for g, h in c.contacts.hand_links(key, side):
        edge = c.contacts._edge(g, h)
        if part is None or edge.geom_b == part:
            total += edge.force_n
            hit = True
    return total, hit


def inventory(c):
    from contact_planner import CONTAINERS

    result = {base: [] for base in CONTAINERS}
    graph = c.contacts
    for code in graph._birth:
        i, j = divmod(code, graph.width)
        for base, key in ((graph.owners[i], graph.owners[j]), (graph.owners[j], graph.owners[i])):
            if (
                base in result
                and key in c.physical.entities
                and c.physical.entities[key].kind == "free"
                and key not in result[base]
                and contains(c, base, key)
            ):
                result[base].append(key)
    return result
