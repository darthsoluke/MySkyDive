"""M7 end-to-end SIM_VISION, 3D semantic world model, occlusion, and SQLite memory tests."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from active_search import ActiveSearch
from agent_session import Session
from articulated import DRAWER
from live_context import LiveContext
from memory_store import MemoryStore
from perception_mode import PerceptionMode, poison_catalog
from robot_backend import SimulationBackend
from sensor_runtime import SensorClient
from test_robot_runtime import wait
from vision_perception import VisionDetector
from wet_cell import WetCell
from world_model import WorldModel


class SimVisionTests(unittest.TestCase):
    def test_zero_truth_leak_and_poisoned_catalog(self):
        """Poisoned simulator catalog (+500 mm) must have zero impact on SIM_VISION."""
        with SimulationBackend() as b, SensorClient(b) as d:
            b.set_perception_mode(PerceptionMode.SIM_VISION)
            # In SIM_VISION, picking without a visually estimated pose must be refused.
            with self.assertRaises(ValueError):
                b.start([{"op": "pick", "object": "bottle"}])
                f = wait(b, lambda s: not s.robot["busy"], timeout=15)
                if f.execution.error:
                    raise ValueError(f.execution.error)

            # Look down at the central bench and localize cube/jar/bottle purely from RGB-D.
            world = WorldModel(VisionDetector())
            search = ActiveSearch(b, d, world)
            search.observe(0.0, 60.0, waist=15.0, settle_s=0.2)

            # Verify every central object was detected from rendered RGB-D within <= 18 mm.
            snap = b.latest()
            truth = {o["id"]: np.array(o["position_mm"]) for o in snap.objects if "position_mm" in o}
            poisoned = {o["id"]: o for o in poison_catalog(snap.objects)}

            for key in ("cube", "jar", "bottle"):
                trk = world.get(key)
                self.assertIsNotNone(trk, f"{key} not detected by pure RGB-D")
                self.assertEqual(trk.visibility, "visible")
                err_mm = float(np.linalg.norm(np.array(trk.pose_mm) - truth[key]))
                self.assertLess(err_mm, 18.0, f"{key} RGB-D err {err_mm:.1f} mm")
                # Poisoned catalog is > 700 mm away and never enters WorldModel!
                poison_dist = float(
                    np.linalg.norm(np.array(trk.pose_mm) - np.array(poisoned[key]["position_mm"]))
                )
                self.assertGreater(poison_dist, 650.0)

            # Verify Session (System 2) and LiveContext (System 1) leak ZERO ground-truth positions.
            b.sync()
            c_proxy = SimpleNamespace(
                state=lambda: b.state(),
                frame=snap,
                bodies=("jar", "cube", "bottle"),
                bench_parking=lambda: {"secret_truth_park": [999, 999]},
                perception_mode=PerceptionMode.SIM_VISION,
            )
            view = SimpleNamespace(
                cell=c_proxy,
                rgba=np.zeros((8, 8, 4), np.uint8),
                selected="bottle",
                catalog=lambda: poisoned,
            )
            session = Session(
                "拿起瓶子", "mock", view, True, world_model=world, mode=PerceptionMode.SIM_VISION
            )
            req = session.request(view, [])
            req.pop("jpeg")
            raw_json = json.dumps(req)
            self.assertNotIn("secret_truth_park", raw_json)
            self.assertNotIn("position_mm", json.dumps(req["objects"]))
            self.assertIn("world_model", req["state"])
            self.assertEqual(req["state"]["world_model"]["perception_mode"], "SIM_VISION")

            live = LiveContext(
                b, None, None, None, world_model=world, mode=PerceptionMode.SIM_VISION
            )
            live.connect(1, ["physical_ops"])
            desc = live.describe(snap)
            self.assertEqual(desc["perception_mode"], "SIM_VISION")
            self.assertIn("tracked_objects", desc["world_model"])

    def test_occlusion_permanence_and_sqlite_cross_session_retrieval(self):
        """Observe marker in open drawer -> close drawer (occluded) -> save SQLite ->
        fresh WorldModel recalls marker in drawer -> active open + RGB-D re-detect + pure-vision pick!
        """
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "long_term_memory.sqlite3"
            with SimulationBackend() as b, SensorClient(b) as d, MemoryStore(db_path) as mem:
                b.set_perception_mode(PerceptionMode.SIM_VISION)
                world1 = WorldModel()
                search1 = ActiveSearch(b, d, world1, mem)

                # Session 1: Open drawer, observe marker via Process D RGB-D, persist to SQLite.
                b.start([{"op": "slide", "object": DRAWER, "distance_mm": 275.0}])
                f_open = wait(b, lambda s: not s.robot["busy"], timeout=45)
                self.assertIsNone(f_open.execution.error)
                search1.observe(0.0, 55.0, settle_s=0.35)
                m1 = world1.get("marker")
                self.assertIsNotNone(m1)
                self.assertEqual(m1.visibility, "visible")
                self.assertEqual(m1.contained_in, DRAWER)

                # Close drawer and re-observe: marker must persist as 'occluded' inside drawer!
                b.start([{"op": "slide", "object": DRAWER, "action": "close"}])
                f_closed = wait(b, lambda s: not s.robot["busy"], timeout=45)
                self.assertIsNone(f_closed.execution.error)
                search1.observe(0.0, 55.0, settle_s=0.35)
                m_occ = world1.get("marker")
                self.assertIsNotNone(m_occ)
                self.assertEqual(m_occ.visibility, "occluded")
                self.assertEqual(m_occ.contained_in, DRAWER)
                mem.save_world(world1)

                # Session 2: Brand-new WorldModel loaded strictly from SQLite; also perturb marker XY!
                b.rearrange("marker", dx_mm=14.0, dy_mm=-18.0)
                world2 = WorldModel()
                loaded = mem.load_world(world2)
                self.assertGreaterEqual(loaded, 1)
                recalled = mem.recall("marker")
                self.assertIsNotNone(recalled)
                self.assertEqual(recalled["contained_in"], DRAWER)

                # ActiveSearch recalls drawer containment, opens drawer, visually re-detects the
                # shifted marker via RGB-D, and executes a pure-vision 5-finger tactile pick!
                search2 = ActiveSearch(b, d, world2, mem)
                picked = search2.find_and_retrieve("marker")
                snap = b.latest()
                self.assertEqual(snap.grasp.object_id, "marker")
                self.assertTrue(snap.grasp.stable)
                self.assertEqual(picked.visibility, "held")
                self.assertEqual(picked.held_by, "right")

    def test_rearranged_table_active_search_and_pure_vision_pick(self):
        """Rearrange bottle on the central table to an unseen position, sweep gaze in SIM_VISION,
        detect new location purely from Process D RGB-D, and physically pick using ONLY vision pose.
        """
        with SimulationBackend() as b, SensorClient(b) as d:
            b.set_perception_mode(PerceptionMode.SIM_VISION)
            # Rearrange bottle to an unseen offset on the bench.
            b.rearrange("bottle", dx_mm=-32.0, dy_mm=-24.0)
            time.sleep(0.1)
            world = WorldModel()
            search = ActiveSearch(b, d, world)
            picked = search.find_and_retrieve("bottle")
            snap = b.latest()
            self.assertEqual(snap.grasp.object_id, "bottle")
            self.assertTrue(snap.grasp.stable)
            self.assertEqual(picked.visibility, "held")

    def test_sim_vision_executor_blocks_truth_read(self):
        """Direct WetCell unit guard: SIM_VISION pick rejects missing perceived_mm."""
        c = WetCell()
        c.set_perception_mode(PerceptionMode.SIM_VISION)
        c.start([{"op": "pick", "object": "cube"}])
        for _ in range(50):
            if not c.busy:
                break
            c.step_control()
        self.assertIsNotNone(c.error)
        self.assertIn("SIM_VISION", c.error)
        c.close()


if __name__ == "__main__":
    unittest.main()
