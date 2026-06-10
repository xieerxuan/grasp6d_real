from __future__ import annotations

from grasp6d_real.workspace.base_workspace import BaseWorkspace


class TrainCVAEEvaluatorWorkspace(BaseWorkspace):
    mode = "train"

    def _run(self) -> dict:
        self.logger.info("evaluator train workspace skeleton ready")
        return self.summary()
