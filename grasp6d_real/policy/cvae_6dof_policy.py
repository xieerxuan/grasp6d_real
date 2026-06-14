from __future__ import annotations

from typing import Any

from grasp6d_real.model.cvae import CVAESampler
from grasp6d_real.model.evaluator import CVAEGraspEvaluator
from grasp6d_real.model.refiner import GradientGraspRefiner
from grasp6d_real.policy.base_6dof_policy import Base6DGraspPolicy, SixDoFGraspPolicyOutput

CVAE6DGraspPolicyOutput = SixDoFGraspPolicyOutput


class CVAE6DGraspPolicy(Base6DGraspPolicy):
    def __init__(
        self,
        sampler: CVAESampler,
        evaluator: CVAEGraspEvaluator | None = None,
        refiner: GradientGraspRefiner | None = None,
        cfg: Any = None,
    ) -> None:
        super().__init__(
            sampler=sampler,
            evaluator=evaluator,
            refiner=refiner,
            cfg=cfg,
        )


__all__ = ["CVAE6DGraspPolicy", "CVAE6DGraspPolicyOutput"]
