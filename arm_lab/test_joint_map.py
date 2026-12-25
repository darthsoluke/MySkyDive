"""Physical wrist coupling and deterministic simulator address contracts."""

import ast
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_map import RobotJointMap

LAB = Path(__file__).resolve().parent


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = mj.MjModel.from_xml_path(str(LAB / "wet.xml"))
        cls.j = RobotJointMap.build(cls.m)

    def test_tree(self):
        m = self.m
        self.assertEqual(m.nu, 58)
        self.assertFalse(any(m.geom(i).name.endswith("_pad") for i in range(m.ngeom)))
        self.assertFalse(any(m.joint(i).name.endswith("_slide") for i in range(m.njnt)))
        for side, wrist in (("left", "aux_r7"), ("right", "r7")):
            a = self.j.side(side)
            self.assertEqual(a.palm_body, m.body(side + "_hand_C_MC").id)
            self.assertEqual(m.body_parentid[a.palm_body], m.body(wrist).id)
            self.assertEqual(m.body_mocapid[a.palm_body], -1)
            self.assertEqual(m.body_jntnum[a.palm_body], 0)
            self.assertTrue((m.body_gravcomp[a.bodies] == 1).all())
            for sensor in (a.force_sensor, a.torque_sensor):
                self.assertEqual(m.site_bodyid[m.sensor_objid[sensor]], a.palm_body)
            self.assertEqual(len(a.hand.names), 22)
            self.assertEqual(len(a.arm.names), 7)
            self.assertEqual(len(set(a.bodies)), 23)
            self.assertEqual(len(a.tips), 5)
            self.assertTrue((m.geom_type[a.tips] == mj.mjtGeom.mjGEOM_MESH).all())

    def test_addresses(self):
        m = self.m
        motors = []
        pos = []
        vel = []
        for a in self.j.arms.values():
            for g in (a.arm, a.hand):
                for i, name in enumerate(g.names):
                    joint = m.joint(name)
                    self.assertEqual(g.qpos[i], joint.qposadr[0])
                    self.assertEqual(g.qvel[i], joint.dofadr[0])
                    self.assertEqual(m.actuator_trnid[g.ctrl[i], 0], joint.id)
                motors.extend(g.ctrl)
                pos.extend(g.qpos)
                vel.extend(g.qvel)
        self.assertEqual(sorted(motors), list(range(m.nu)))
        self.assertEqual(set(vel), set(self.j.robot_dofs))
        self.assertEqual(len(self.j.objects), 20)
        self.assertTrue({"block", "jar", "bottle", "marker"} <= self.j.objects.keys())
        for name in self.j.objects:
            b = self.j.free_body(name)
            pos.extend(b.qpos)
            vel.extend(b.qvel)
        self.assertTrue(
            {"tray_x", "tray_y", "drawer_x", "door_z", "button_z", "dial_z", "travel"}
            <= self.j.passive.keys()
        )
        for name, jid in self.j.passive.items():
            self.assertEqual(m.joint(name).id, jid)
            pos.append(m.joint(name).qposadr[0])
            vel.append(m.joint(name).dofadr[0])
        self.assertEqual(sorted(pos), list(range(m.nq)))
        self.assertEqual(sorted(vel), list(range(m.nv)))
        self.assertEqual(set(self.j.mocaps.values()), set(range(m.nmocap)))

    def test_finite_difference(self):
        m = self.m
        d = mj.MjData(m)
        rng = np.random.default_rng(62841)
        eps = 1e-6
        errors = np.zeros(2)
        for _ in range(20):
            for a in self.j.arms.values():
                d.qpos[a.arm.qpos] = rng.uniform(-1.0, 1.0, 7)
                d.qpos[a.hand.qpos] = rng.uniform(*m.jnt_range[a.hand.joint_ids].T)
            q = d.qpos.copy()
            for side, opp in (("right", "left"), ("left", "right")):
                d.qpos[:] = q
                mj.mj_forward(m, d)
                a = self.j.side(side)
                mass = np.empty((m.nv, m.nv))
                mj.mj_fullM(m, mass, d.qM)
                self.assertGreater(np.linalg.norm(mass[np.ix_(a.arm.qvel, a.hand.qvel)]), 1e-6)
                J = np.zeros((5, 6, m.nv))
                for i, g in enumerate(a.tips):
                    mj.mj_jacGeom(m, d, J[i, :3], J[i, 3:], g)
                other = self.j.side(opp).arm.qvel
                self.assertFalse(J[:, :, other].any())
                R = d.geom_xmat[a.tips].reshape(-1, 3, 3)
                for dof in np.r_[a.arm.qvel, other]:
                    samples = []
                    for sign in (1, -1):
                        d.qpos[:] = q
                        diff = np.zeros(m.nv)
                        diff[dof] = sign
                        mj.mj_integratePos(m, d.qpos, diff, eps)
                        mj.mj_fwdPosition(m, d)
                        samples.append((d.geom_xpos[a.tips], d.geom_xmat[a.tips].reshape(-1, 3, 3)))
                    (x1, r1), (x2, r2) = samples
                    dr = ((r1 - r2) / (2 * eps)) @ R.transpose(0, 2, 1)
                    omega = dr[:, [2, 0, 1], [1, 2, 0]]
                    errors = np.maximum(
                        errors,
                        [
                            abs((x1 - x2) / (2 * eps) - J[:, :3, dof]).max(),
                            abs(omega - J[:, 3:, dof]).max(),
                        ],
                    )
            d.qpos[:] = q
        print("Jacobian max linear/angular error", errors)
        self.assertLess(errors.max(), 1e-4)

    def test_no_literal_addresses(self):
        for stem in (
            "grasp_controller",
            "contact_estimator",
            "tactile",
            "room_tasks",
            "wet_cell",
            "sharpa_control",
            "body_motion",
            "free_motion",
            "execution",
            "action_constraints",
            "skill_runtime",
            "twist_cube",
            "inhand",
            "dexterity",
            "twin_driver",
        ):
            tree = ast.parse((LAB / (stem + ".py")).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Attribute):
                    continue
                if node.value.attr not in (
                    "qpos",
                    "qvel",
                    "ctrl",
                    "mocap_pos",
                    "mocap_quat",
                    "actuator_force",
                    "qfrc_applied",
                ):
                    continue
                # A slice of the map's object-local layout (e.g. xyz within
                # a 7-value free joint) is not an absolute MjData address.
                if ast.unparse(node.value.value).split(".")[-1] not in (
                    "d",
                    "data",
                    "probe",
                    "trial",
                ):
                    continue
                index = node.slice
                if isinstance(index, ast.Tuple):
                    index = index.elts[0]
                if isinstance(index, ast.Slice):
                    self.assertFalse(
                        any(isinstance(x, ast.Constant) for x in (index.lower, index.upper)),
                        (stem, node.lineno),
                    )
                else:
                    self.assertNotIsInstance(
                        index, (ast.Constant, ast.UnaryOp, ast.List), (stem, node.lineno)
                    )


if __name__ == "__main__":
    unittest.main()
