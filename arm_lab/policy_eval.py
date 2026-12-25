"""Domain-randomized evaluation harness for pluggable SkillPolicy rollouts."""

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from demo_recorder import DemoRecorder
from skill_policy import PolicyRunner, SkillPolicy
from wet_cell import WetCell


@dataclass(frozen=True, slots=True)
class DomainRandomization:
    goal_jitter_mm: float = 18.0
    friction_scale: tuple[float, float] = (0.85, 1.15)
    mass_scale: tuple[float, float] = (0.90, 1.10)


class RandomizedCell(WetCell):
    def __init__(self, mass_scale: float = 1.0, friction_scale: float = 1.0):
        self._mass_scale = float(mass_scale)
        self._friction_scale = float(friction_scale)
        super().__init__()

    def load_model(self):
        spec = mj.MjSpec.from_file(str(Path(__file__).with_name(self.model)))
        for name in ("amber", "sample", "cube"):
            g = spec.geom(name)
            g.friction[0] *= self._friction_scale
            g.mass *= self._mass_scale
        return spec.compile()


class PolicyEvaluator:
    """Runs a pluggable SkillPolicy across seeded domain-randomized episodes."""

    def __init__(self, policy: SkillPolicy, *, randomization: DomainRandomization | None = None):
        self.policy = policy
        self.randomization = randomization or DomainRandomization()

    def evaluate(
        self,
        base_goal_mm,
        *,
        seeds: tuple[int, ...] = (101, 102, 103, 104),
        arm: str = "right",
        record_dir: str | Path | None = None,
    ) -> dict:
        base = np.asarray(base_goal_mm, dtype=float)
        episodes = []
        with PolicyRunner(self.policy) as runner:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                mass_s = float(rng.uniform(*self.randomization.mass_scale))
                fric_s = float(rng.uniform(*self.randomization.friction_scale))
                jitter = rng.uniform(
                    -self.randomization.goal_jitter_mm,
                    self.randomization.goal_jitter_mm,
                    size=3,
                )
                goal = base + jitter
                cell = RandomizedCell(mass_scale=mass_s, friction_scale=fric_s)
                rec = (
                    DemoRecorder(
                        f"eval_{self.policy.name}",
                        seed=seed,
                        domain_params={
                            "mass_scale": round(mass_s, 4),
                            "friction_scale": round(fric_s, 4),
                            "goal_mm": goal.round(2).tolist(),
                        },
                    )
                    if record_dir is not None
                    else None
                )
                try:
                    res = runner.run_on_cell(cell, goal, arm=arm, recorder=rec)
                    ok = res.status == "reached" and res.safety_fallbacks == 0
                    if rec is not None:
                        rec.save(Path(record_dir) / f"seed_{seed}", success=ok)
                    episodes.append(
                        {
                            "seed": seed,
                            "ok": ok,
                            "status": res.status,
                            "final_error_mm": round(res.final_error_mm, 3),
                            "p95_infer_ms": round(res.p95_infer_ms, 3),
                            "safety_fallbacks": res.safety_fallbacks,
                            "chunks": res.chunks_executed,
                        }
                    )
                finally:
                    cell.close()

        passed = sum(e["ok"] for e in episodes)
        return {
            "policy": self.policy.name,
            "total": len(episodes),
            "passed": passed,
            "success_rate": passed / max(1, len(episodes)),
            "max_error_mm": max((e["final_error_mm"] for e in episodes), default=0.0),
            "safety_fallbacks": sum(e["safety_fallbacks"] for e in episodes),
            "episodes": episodes,
        }
