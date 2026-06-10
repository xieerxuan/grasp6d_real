from __future__ import annotations

from grasp6d_real.workspace.base_workspace import BaseWorkspace


class TrainCVAEJointWorkspace(BaseWorkspace):
    mode = "train"

    def _run(self) -> dict:
        self.logger.info("joint train workspace skeleton ready")
        return self.summary()
