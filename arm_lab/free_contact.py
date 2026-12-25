"""General, pose-free dual-arm embodied contact primitives.

Start from the requested arm's current 6D pose without docking or object
whitelists, authorizing only distal hand contact with the scene while keeping
arm-link, torso, and arm-to-arm collision barriers active.
"""

import numpy as np
from compliant_control import Admittance


def _scene_physics_force(c, side):
    """Return 3D contact force exerted by `side`'s hand on scene_physics objects (table axes, N)."""
    sp = getattr(c, "scene_physics", None)
    if sp is None:
        return np.zeros(3)
    active = getattr(sp, "active_contacts", None)
    if active:
        total = np.zeros(3)
        found = False
        for sc in active:
            if getattr(sc, "arm", None) == side:
                arr = np.asarray(sc.force_n, dtype=float)
                if arr.shape == (3,) and np.isfinite(arr).all():
                    total += arr
                    found = True
        if found:
            return total
    by_arm = getattr(sp, "force_by_arm", None)
    if by_arm is None or side not in by_arm:
        return np.zeros(3)
    val = by_arm[side]
    if val is None:
        return np.zeros(3)
    arr = np.asarray(val, dtype=float)
    if arr.shape == (3,) and np.isfinite(arr).all():
        # ScenePhysicsPool.force_by_arm accumulates reaction on hand (-f_hand_on_obj).
        return -arr.copy()
    if arr.ndim == 0 and np.isfinite(arr):
        return np.array([0.0, 0.0, -float(arr)])
    return np.zeros(3)


def _hand_contact_info(c, side):
    """Return (has_mujoco_contact, has_palm_contact, contacted_name)."""
    touch = c.touch[side]
    has_contact = touch.points > 0
    has_palm = False
    contacted = touch.key
    graph = c.contacts
    hand_mask = c.collision.hand_geoms[side]
    robot_roots = c.collision.robot_roots
    m = c.m
    palm_body = c.jmap.side(side).palm_body
    for code in graph._birth:
        g, h = divmod(code, graph.width)
        if g < len(hand_mask) and hand_mask[g]:
            hand_g, other_g = g, h
        elif h < len(hand_mask) and hand_mask[h]:
            hand_g, other_g = h, g
        else:
            continue
        if m.body_rootid[m.geom_bodyid[other_g]] in robot_roots:
            continue
        has_contact = True
        if m.geom_bodyid[hand_g] == palm_body:
            has_palm = True
        if contacted is None:
            contacted = graph.owners[other_g]
    if contacted is None:
        sp = getattr(c, "scene_physics", None)
        if sp is not None:
            for sc in getattr(sp, "active_contacts", ()):
                if getattr(sc, "arm", None) == side:
                    contacted = getattr(sc, "object_id", None)
                    if contacted is not None:
                        break
            if contacted is None:
                by_arm = getattr(sp, "contacted_by_arm", None)
                if by_arm is not None and side in by_arm:
                    contacted = by_arm[side]
    return has_contact, has_palm, contacted


def _palm_contact_force(c, side):
    """Sum exact MuJoCo contact forces exerted by the hand geoms on non-robot geoms."""
    graph = c.contacts
    hand_mask = c.collision.hand_geoms[side]
    robot_roots = c.collision.robot_roots
    m = c.m
    total = np.zeros(3)
    for code in graph._birth:
        g, h = divmod(code, graph.width)
        if g < len(hand_mask) and hand_mask[g]:
            hand_g, other_g = g, h
        elif h < len(hand_mask) and hand_mask[h]:
            hand_g, other_g = h, g
        else:
            continue
        if m.body_rootid[m.geom_bodyid[other_g]] in robot_roots:
            continue
        edge = graph._edge(hand_g, other_g)
        total += np.asarray(edge.force_n, dtype=float)
    return total


def _measured_force(c, side):
    """Combine MuJoCo wrist 6D FT, 5-finger tactile force, and optional scene_physics.

    Returns a 3D force vector in table axes (Newtons) representing the force
    exerted by the hand on the contacted environment.
    """
    touch = c.touch[side]
    tactile = np.asarray(touch.xyz, dtype=float).sum(axis=0)
    wrist = np.asarray(touch.wrench[:3], dtype=float)
    scene_f = _scene_physics_force(c, side)
    has_contact, has_palm, _ = _hand_contact_info(c, side)
    if has_contact:
        tn = float(np.linalg.norm(tactile))
        wn = float(np.linalg.norm(wrist))
        if tn > 1e-6:
            if has_palm and wn > tn:
                # Wrist FT already reflects d.xfrc_applied reaction from scene_physics.
                return wrist
            return tactile + scene_f
        if wn > 1e-6:
            return wrist
        return _palm_contact_force(c, side) + scene_f
    if float(np.linalg.norm(scene_f)) > 1e-6:
        return scene_f
    qvel = c.d.qvel[c.jmap.side(side).arm.qvel]
    qacc = c.d.qacc[c.jmap.side(side).arm.qvel]
    if (
        np.linalg.norm(qvel) < 1e-5
        and np.linalg.norm(qacc) < 1e-4
        and np.linalg.norm(wrist) > 1e-3
    ):
        return wrist
    return np.zeros(3)


def _ramp_ticks(speed_mm_s, limit_n, dt):
    """Smooth startup ramp ticks keeping hand inertial wrist force below limit_n."""
    speed_m_s = speed_mm_s * 0.001
    max_accel = max(0.15, min(1.0, 0.35 * limit_n / 1.3))
    ticks = round((speed_m_s / max_accel) / dt)
    return max(25, min(250, ticks))


def _orthogonal_axis(axis):
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ortho = ref - axis * (ref @ axis)
    return ortho / np.linalg.norm(ortho)


def approach_contact(c, step):
    """Move arm TCP along a 3D direction from its current pose until real contact."""
    arm = step.get("arm", "right")
    start_pose = c.wbc.pose(c, arm).copy()
    start_pos = start_pose[:3].copy()
    orient = start_pose[3:].copy()

    if "direction" in step:
        axis = np.asarray(step["direction"], dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-8:
            raise ValueError("方向无效")
        axis /= norm
        default_dist = 180.0
    elif "target_mm" in step:
        delta = np.asarray(step["target_mm"], dtype=float) - start_pos
        dist = float(np.linalg.norm(delta))
        if dist < 1e-6:
            raise ValueError("目标位置与当前位置重合")
        axis = delta / dist
        default_dist = float(np.clip(dist + 25.0, 5.0, 450.0))
    else:
        raise ValueError("需要探测方向或目标位置")

    max_distance_mm = float(step.get("max_distance_mm", default_dist))
    speed_mm_s = float(step.get("speed_mm_s", 45.0))
    force_n = float(step.get("force_n", 1.2))
    limit_n = float(step.get("limit_n", 18.0))

    dt = c.m.opt.timestep
    ramp = _ramp_ticks(speed_mm_s, limit_n, dt)
    max_ticks = int(np.ceil((max_distance_mm / speed_mm_s) / dt)) + ramp + 100

    c.collision.allow_distal(c, arm, limit_n, c.seq + max_ticks + 500)
    c.primitive.enter("Approach")
    p = start_pos.copy()
    peak = 0.0
    travel = 0.0
    contacted = None
    hit = False

    try:
        c.primitive.enter("EstablishContact")
        for i in range(max_ticks):
            u = min(1.0, (i + 1) / ramp)
            scale = u * u * (3.0 - 2.0 * u)
            ds = min(max_distance_mm - travel, speed_mm_s * dt * scale)
            if ds <= 0.0:
                break
            p = p + axis * ds
            travel += ds
            c.wbc.step(c, {arm: np.r_[p, orient]}, c.body_axes)
            yield None

            measured = _measured_force(c, arm)
            mag = float(np.linalg.norm(measured))
            proj = abs(float(measured @ axis))
            peak = max(peak, mag)
            if mag > limit_n:
                raise ValueError("Blocked · 接触超力")
            if mag >= force_n or proj >= force_n:
                _, _, contacted = _hand_contact_info(c, arm)
                hit = True
                break

        c.primitive.enter("Verify")
        if not hit:
            raise ValueError("LostContact · 探测距离耗尽未检测到接触")
        group = c.jmap.side(arm).arm
        c.d.ctrl[group.ctrl] = c.d.qpos[group.qpos]
    finally:
        peak = max(
            peak,
            float(np.linalg.norm(_measured_force(c, arm))),
            float(np.linalg.norm(_palm_contact_force(c, arm))),
        )
        c.primitive.last = {
            "op": "approach_contact",
            "arm": arm,
            "object": step.get("object"),
            "peak_n": float(peak),
            "travel_mm": float(travel),
            "contact_point_mm": c.wbc.pose(c, arm)[:3].round(2).tolist(),
            "contacted": contacted,
        }
        c.wbc.reset(arm)
        c.collision.allow(c, arm, None)


def compliant_move(c, step):
    """Move arm TCP compliantly along an arbitrary 3D axis using task-space admittance."""
    arm = step.get("arm", "right")
    start_pose = c.wbc.pose(c, arm).copy()
    start_pos = start_pose[:3].copy()
    orient = start_pose[3:].copy()

    if "direction" in step:
        raw = np.asarray(step["direction"], dtype=float)
        default_dist = 100.0
    elif "tangent" in step:
        raw = np.asarray(step["tangent"], dtype=float)
        default_dist = 100.0
    elif "delta_mm" in step:
        raw = np.asarray(step["delta_mm"], dtype=float)
        default_dist = float(np.linalg.norm(raw))
    else:
        raise ValueError("需要运动方向")

    norm = float(np.linalg.norm(raw))
    if norm < 1e-8:
        raise ValueError("运动方向无效")
    axis = raw / norm
    distance_mm = float(step.get("distance_mm", default_dist))
    if distance_mm < 0.0:
        axis = -axis
        distance_mm = abs(distance_mm)
    if distance_mm <= 0.0 or distance_mm > 450.0:
        raise ValueError("运动距离超出范围")

    speed_mm_s = float(step.get("speed_mm_s", 55.0))
    force_n = float(step.get("force_n", 0.0))
    limit_n = float(step.get("limit_n", 22.0))
    stiffness = float(step.get("stiffness", 550.0))

    if "normal" in step:
        normal = np.asarray(step["normal"], dtype=float)
        normal = normal - axis * (normal @ axis)
        n_norm = float(np.linalg.norm(normal))
        if n_norm < 1e-8:
            raise ValueError("接触法向与运动方向共线")
        normal /= n_norm
        target_force = normal * force_n
    else:
        target_force = np.zeros(3)

    dt = c.m.opt.timestep
    speed_m_s = speed_mm_s * 0.001
    a_max = max(0.15, min(0.8, 0.35 * limit_n / 1.3))
    ramp = _ramp_ticks(speed_mm_s, limit_n, dt)
    max_ticks = int(np.ceil((distance_mm / speed_mm_s) / dt)) + 2 * ramp + 400
    adm = Admittance(axis, dt, limit_n, stiffness)

    c.collision.allow_distal(c, arm, limit_n, c.seq + max_ticks + 500)
    c.primitive.enter("Execute")
    p = start_pos.copy()
    peak = 0.0
    travel = 0.0

    try:
        for i in range(max_ticks):
            measured = _measured_force(c, arm)
            peak = max(peak, float(np.linalg.norm(measured)))

            remaining = distance_mm - travel
            if remaining <= 1e-6:
                break
            u = min(1.0, (i + 1) / ramp)
            scale = u * u * (3.0 - 2.0 * u)
            rem_m = remaining * 0.001
            v_brake = max(0.004, float(np.sqrt(2.0 * a_max * rem_m)))
            step_speed = min(speed_m_s * scale, v_brake, rem_m / dt)
            vm = axis * step_speed
            v = adm.step(vm, measured, target_force)
            p = p + v * (dt * 1000.0)
            travel += step_speed * dt * 1000.0
            c.wbc.step(c, {arm: np.r_[p, orient]}, c.body_axes)
            yield None

        # Brief settle check after reaching target travel.
        for _ in range(25):
            measured = _measured_force(c, arm)
            peak = max(peak, float(np.linalg.norm(measured)))
            v = adm.step(np.zeros(3), measured, target_force)
            p = p + v * (dt * 1000.0)
            c.wbc.step(c, {arm: np.r_[p, orient]}, c.body_axes)
            yield None

        c.primitive.enter("Verify")
    finally:
        peak = max(
            peak,
            float(np.linalg.norm(_measured_force(c, arm))),
            float(np.linalg.norm(_palm_contact_force(c, arm))),
        )
        c.primitive.last = {
            "op": "compliant_move",
            "arm": arm,
            "object": step.get("object"),
            "peak_n": float(peak),
            "travel_mm": float(travel),
            "final_tcp_mm": c.wbc.pose(c, arm)[:3].round(2).tolist(),
        }
        c.wbc.reset(arm)
        c.collision.allow(c, arm, None)


def apply_wrench(c, step):
    """Apply and hold a bounded contact force along an arbitrary 3D direction."""
    arm = step.get("arm", "right")
    start_pose = c.wbc.pose(c, arm).copy()
    start_pos = start_pose[:3].copy()
    orient = start_pose[3:].copy()

    raw = np.asarray(step.get("direction"), dtype=float)
    norm = float(np.linalg.norm(raw))
    if norm < 1e-8:
        raise ValueError("施力方向无效")
    axis = raw / norm

    force_n = float(step.get("force_n", 3.0))
    duration_s = float(step.get("duration_s", 0.35))
    limit_n = float(step.get("limit_n", 22.0))
    max_travel_mm = float(step.get("max_travel_mm", 60.0))

    dt = c.m.opt.timestep
    hold_target = max(1, round(duration_s / dt))
    approach_speed_mm_s = max(5.0, min(40.0, force_n * 1000.0 / 38.0))
    max_ticks = int(np.ceil((max_travel_mm / approach_speed_mm_s) / dt)) + hold_target + 800

    ortho = _orthogonal_axis(axis)
    adm = Admittance(ortho, dt, limit_n, stiffness=0.0)
    target_force = axis * force_n

    c.collision.allow_distal(c, arm, limit_n, c.seq + max_ticks + 500)
    c.primitive.enter("EstablishContact")
    p = start_pos.copy()
    peak = 0.0
    travel = 0.0
    hold_ticks = 0
    contacted = None
    entered_execute = False

    try:
        for _ in range(max_ticks):
            measured = _measured_force(c, arm)
            mag = float(np.linalg.norm(measured))
            axial = float(measured @ axis)
            peak = max(peak, mag)

            if axial >= 0.5 * force_n:
                if not entered_execute:
                    c.primitive.enter("Execute")
                    entered_execute = True
                if contacted is None:
                    _, _, contacted = _hand_contact_info(c, arm)
                hold_ticks += 1
                if hold_ticks >= hold_target:
                    break

            v = adm.step(np.zeros(3), measured, target_force)
            v_axial = float(v @ axis)
            disp = float((p - start_pos) @ axis)
            next_disp = disp + v_axial * dt * 1000.0
            if next_disp > max_travel_mm:
                if not entered_execute:
                    raise ValueError("LostContact · 探测行程耗尽未达到目标施力")
                v_axial = 0.0
                next_disp = max_travel_mm
            elif next_disp < -max_travel_mm:
                v_axial = 0.0
                next_disp = -max_travel_mm

            p = start_pos + axis * next_disp
            travel = max(travel, abs(next_disp))
            c.wbc.step(c, {arm: np.r_[p, orient]}, c.body_axes)
            yield None
        else:
            if hold_ticks < hold_target:
                raise ValueError("LostContact · 未能维持目标接触力")

        c.primitive.enter("Verify")
        group = c.jmap.side(arm).arm
        c.d.ctrl[group.ctrl] = c.d.qpos[group.qpos]
    finally:
        peak = max(
            peak,
            float(np.linalg.norm(_measured_force(c, arm))),
            float(np.linalg.norm(_palm_contact_force(c, arm))),
        )
        c.primitive.last = {
            "op": "apply_wrench",
            "arm": arm,
            "object": step.get("object"),
            "peak_n": float(peak),
            "held_s": round(hold_ticks * dt, 4),
            "travel_mm": float(travel),
            "final_tcp_mm": c.wbc.pose(c, arm)[:3].round(2).tolist(),
            "contacted": contacted,
        }
        c.wbc.reset(arm)
        c.collision.allow(c, arm, None)
