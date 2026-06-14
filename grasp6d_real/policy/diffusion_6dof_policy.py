from __future__ import annotations

from typing import Any

from grasp6d_real.model.diffusion import DiffusionGraspSampler
from grasp6d_real.model.evaluator import CVAEGraspEvaluator
from grasp6d_real.model.refiner import GradientGraspRefiner
from grasp6d_real.policy.base_6dof_policy import Base6DGraspPolicy, SixDoFGraspPolicyOutput, _cfg_get

Diffusion6DGraspPolicyOutput = SixDoFGraspPolicyOutput


class Diffusion6DGraspPolicy(Base6DGraspPolicy):
    def __init__(
        self,
        sampler: DiffusionGraspSampler,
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
        sampler_cfg = _cfg_get(cfg, "sampler", {})
        self.sampling_method = str(_cfg_get(sampler_cfg, "sampling_method", "ddpm"))
        self.num_inference_steps = _cfg_get(sampler_cfg, "num_inference_steps", None)
        self.eta = float(_cfg_get(sampler_cfg, "eta", 0.0))

    def _sample_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "method": self.sampling_method,
            "eta": self.eta,
        }
        if self.num_inference_steps is not None:
            kwargs["num_inference_steps"] = int(self.num_inference_steps)
        return kwargs


__all__ = ["Diffusion6DGraspPolicy", "Diffusion6DGraspPolicyOutput"]
