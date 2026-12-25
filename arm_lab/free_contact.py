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
    mobile_follow = bool(step.get("mobile_follow", False))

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
    chassis_shift_mm = 0.0

    def _can_shift_chassis(dx_mm: float, dy_mm: float) -> bool:
        from mobility import BASE, RADIUS

        cand = BASE + c.body_axes[:2] + np.array([dx_mm, dy_mm], dtype=float)
        for box in c.obstacles:
            x0, y0, x1, y1 = box[0], box[1], box[2], box[3]
            if (
                x0 - RADIUS < cand[0] < x1 + RADIUS
                and y0 - RADIUS < cand[1] < y1 + RADIUS
            ):
                return False
        return True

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
            dp_mm = v * (dt * 1000.0)
            p = p + dp_mm
            travel += step_speed * dt * 1000.0
            next_axes = c.body_axes
            if mobile_follow:
                horiz_norm = float(np.hypot(dp_mm[0], dp_mm[1]))
                if horiz_norm > 1e-6:
                    follow = np.array([dp_mm[0] * 0.5, dp_mm[1] * 0.5], dtype=float)
                    if _can_shift_chassis(float(follow[0]), float(follow[1])):
                        next_axes = c.body_axes.copy()
                        next_axes[0] += float(follow[0])
                        next_axes[1] += float(follow[1])
                        chassis_shift_mm += float(np.hypot(follow[0], follow[1]))
            c.wbc.step(c, {arm: np.r_[p, orient]}, next_axes)
            if next_axes is not c.body_axes:
                c.body_axes = next_axes
                c.mount()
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
            "chassis_shift_mm": round(float(chassis_shift_mm), 2),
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


def bimanual_move(c, step):
    """Synchronized dual-arm compliant motion with optional opposing squeeze or hold-and-work."""
    pose_l = c.wbc.pose(c, "left").copy()
    pose_r = c.wbc.pose(c, "right").copy()
    p_l, o_l = pose_l[:3].copy(), pose_l[3:].copy()
    p_r, o_r = pose_r[:3].copy(), pose_r[3:].copy()

    shared_dir = step.get("direction")
    left_raw = step.get("left_direction", shared_dir)
    right_raw = step.get("right_direction", shared_dir)
    if left_raw is None and right_raw is None:
        raise ValueError("双臂协同运动需要至少一个方向向量")

    def _unit(raw, fallback):
        if raw is None:
            return fallback.copy(), False
        vec = np.asarray(raw, dtype=float)
        n = float(np.linalg.norm(vec))
        if n < 1e-8:
            raise ValueError("双臂运动方向无效")
        return vec / n, True

    span_vec = p_r - p_l
    span_norm = float(np.linalg.norm(span_vec))
    inward_l = span_vec / span_norm if span_norm > 1e-3 else np.array([-1.0, 0.0, 0.0])
    inward_r = -inward_l

    axis_l, active_l = _unit(left_raw, inward_l)
    axis_r, active_r = _unit(right_raw, inward_r)

    base_dist = float(step.get("distance_mm", 80.0))
    dist_l = float(step.get("left_distance_mm", base_dist if active_l else 0.0))
    dist_r = float(step.get("right_distance_mm", base_dist if active_r else 0.0))
    if dist_l < 0.0:
        axis_l = -axis_l
        dist_l = abs(dist_l)
    if dist_r < 0.0:
        axis_r = -axis_r
        dist_r = abs(dist_r)
    max_dist = max(dist_l, dist_r)
    if max_dist <= 0.0 or max_dist > 450.0:
        raise ValueError("双臂运动距离超出范围")

    speed_mm_s = float(step.get("speed_mm_s", 50.0))
    squeeze_n = float(step.get("squeeze_n", 0.0))
    left_force_n = float(step.get("left_force_n", 0.0))
    right_force_n = float(step.get("right_force_n", 0.0))
    limit_n = float(step.get("limit_n", 22.0))
    stiffness = float(step.get("stiffness", 550.0))

    dt = c.m.opt.timestep
    speed_m_s = speed_mm_s * 0.001
    a_max = max(0.15, min(0.8, 0.35 * limit_n / 1.3))
    ramp = _ramp_ticks(speed_mm_s, limit_n, dt)
    max_ticks = int(np.ceil((max_dist / speed_mm_s) / dt)) + 2 * ramp + 400

    adm_l = Admittance(axis_l, dt, limit_n, stiffness)
    adm_r = Admittance(axis_r, dt, limit_n, stiffness)

    target_f_l = inward_l * squeeze_n + (axis_l * left_force_n if left_force_n else 0.0)
    target_f_r = inward_r * squeeze_n + (axis_r * right_force_n if right_force_n else 0.0)

    c.collision.allow_distal(c, "left", limit_n, c.seq + max_ticks + 500)
    c.collision.allow_distal(c, "right", limit_n, c.seq + max_ticks + 500)
    c.primitive.enter("Execute")

    peak_l = 0.0
    peak_r = 0.0
    travel_l = 0.0
    travel_r = 0.0

    try:
        for i in range(max_ticks):
            f_l = _measured_force(c, "left")
            f_r = _measured_force(c, "right")
            peak_l = max(peak_l, float(np.linalg.norm(f_l)))
            peak_r = max(peak_r, float(np.linalg.norm(f_r)))

            rem_l = max(0.0, dist_l - travel_l)
            rem_r = max(0.0, dist_r - travel_r)
            if rem_l <= 1e-6 and rem_r <= 1e-6:
                break

            u = min(1.0, (i + 1) / ramp)
            scale = u * u * (3.0 - 2.0 * u)

            if rem_l > 1e-6:
                rem_lm = rem_l * 0.001
                v_bl = max(0.004, float(np.sqrt(2.0 * a_max * rem_lm)))
                sp_l = min(speed_m_s * scale, v_bl, rem_lm / dt)
                vm_l = axis_l * sp_l
                travel_l += sp_l * dt * 1000.0
            else:
                vm_l = np.zeros(3)

            if rem_r > 1e-6:
                rem_rm = rem_r * 0.001
                v_br = max(0.004, float(np.sqrt(2.0 * a_max * rem_rm)))
                sp_r = min(speed_m_s * scale, v_br, rem_rm / dt)
                vm_r = axis_r * sp_r
                travel_r += sp_r * dt * 1000.0
            else:
                vm_r = np.zeros(3)

            vl = adm_l.step(vm_l, f_l, target_f_l)
            vr = adm_r.step(vm_r, f_r, target_f_r)
            p_l = p_l + vl * (dt * 1000.0)
            p_r = p_r + vr * (dt * 1000.0)
            c.wbc.step(c, {"left": np.r_[p_l, o_l], "right": np.r_[p_r, o_r]}, c.body_axes)
            yield None

        for _ in range(25):
            f_l = _measured_force(c, "left")
            f_r = _measured_force(c, "right")
            peak_l = max(peak_l, float(np.linalg.norm(f_l)))
            peak_r = max(peak_r, float(np.linalg.norm(f_r)))
            vl = adm_l.step(np.zeros(3), f_l, target_f_l)
            vr = adm_r.step(np.zeros(3), f_r, target_f_r)
            p_l = p_l + vl * (dt * 1000.0)
            p_r = p_r + vr * (dt * 1000.0)
            c.wbc.step(c, {"left": np.r_[p_l, o_l], "right": np.r_[p_r, o_r]}, c.body_axes)
            yield None

        c.primitive.enter("Verify")
    finally:
        peak_l = max(
            peak_l,
            float(np.linalg.norm(_measured_force(c, "left"))),
            float(np.linalg.norm(_palm_contact_force(c, "left"))),
        )
        peak_r = max(
            peak_r,
            float(np.linalg.norm(_measured_force(c, "right"))),
            float(np.linalg.norm(_palm_contact_force(c, "right"))),
        )
        c.primitive.last = {
            "op": "bimanual_move",
            "arm": "both",
            "object": step.get("object"),
            "peak_n": float(max(peak_l, peak_r)),
            "left_peak_n": float(peak_l),
            "right_peak_n": float(peak_r),
            "left_travel_mm": float(travel_l),
            "right_travel_mm": float(travel_r),
            "left_tcp_mm": c.wbc.pose(c, "left")[:3].round(2).tolist(),
            "right_tcp_mm": c.wbc.pose(c, "right")[:3].round(2).tolist(),
        }
        c.wbc.reset("left")
        c.wbc.reset("right")
        c.collision.allow(c, "left", None)
        c.collision.allow(c, "right", None)


def dual_reach(c, step):
    """Synchronized 500 Hz dual-arm 6D reach moving left and right arms together in one call."""
    start_l = c.wbc.pose(c, "left").copy()
    start_r = c.wbc.pose(c, "right").copy()
    goal_l = np.array(
        [
            float(step["left_x"]),
            float(step["left_y"]),
            float(step["left_z"]),
            float(step.get("left_roll", start_l[3])),
            float(step.get("left_pitch", start_l[4])),
            float(step.get("left_yaw", start_l[5])),
        ],
        dtype=float,
    )
    goal_r = np.array(
        [
            float(step["right_x"]),
            float(step["right_y"]),
            float(step["right_z"]),
            float(step.get("right_roll", start_r[3])),
            float(step.get("right_pitch", start_r[4])),
            float(step.get("right_yaw", start_r[5])),
        ],
        dtype=float,
    )
    allow_contact = bool(step.get("allow_contact", False))
    limit_n = float(step.get("limit_n", 22.0))

    dist_l = float(np.linalg.norm(goal_l[:3] - start_l[:3]))
    dist_r = float(np.linalg.norm(goal_r[:3] - start_r[:3]))
    ang_l = float(np.max(np.abs(goal_l[3:] - start_l[3:])))
    ang_r = float(np.max(np.abs(goal_r[3:] - start_r[3:])))
    default_dur = max(0.32, max(dist_l, dist_r) / 260.0, max(ang_l, ang_r) / 110.0)
    duration = float(step.get("duration", default_dur))
    dt = c.m.opt.timestep
    ticks = max(1, int(np.ceil(duration / dt)))

    if allow_contact:
        c.collision.allow_distal(c, "left", limit_n, c.seq + ticks + 500)
        c.collision.allow_distal(c, "right", limit_n, c.seq + ticks + 500)

    c.primitive.enter("Execute")
    peak_l = 0.0
    peak_r = 0.0
    try:
        for i in range(ticks):
            u = (i + 1) / ticks
            s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
            p_l = start_l + (goal_l - start_l) * s
            p_r = start_r + (goal_r - start_r) * s
            c.wbc.step(c, {"left": p_l, "right": p_r}, c.body_axes)
            yield None
            if allow_contact:
                fl = float(np.linalg.norm(_measured_force(c, "left")))
                fr = float(np.linalg.norm(_measured_force(c, "right")))
                peak_l = max(peak_l, fl)
                peak_r = max(peak_r, fr)
                if fl > limit_n or fr > limit_n:
                    raise ValueError("Blocked · 接触超力")

        for _ in range(25):
            c.wbc.step(c, {"left": goal_l, "right": goal_r}, c.body_axes)
            yield None
        c.primitive.enter("Verify")
    finally:
        peak_l = max(peak_l, float(np.linalg.norm(_measured_force(c, "left"))))
        peak_r = max(peak_r, float(np.linalg.norm(_measured_force(c, "right"))))
        c.primitive.last = {
            "op": "dual_reach",
            "arm": "both",
            "object": step.get("object"),
            "peak_n": float(max(peak_l, peak_r)),
            "left_peak_n": float(peak_l),
            "right_peak_n": float(peak_r),
            "left_tcp_mm": c.wbc.pose(c, "left")[:3].round(2).tolist(),
            "right_tcp_mm": c.wbc.pose(c, "right")[:3].round(2).tolist(),
        }
        c.wbc.reset("left")
        c.wbc.reset("right")
        if allow_contact:
            c.collision.allow(c, "left", None)
            c.collision.allow(c, "right", None)
