from __future__ import annotations

from grasp6d_real.workspace.base_workspace import BaseWorkspace


class EvalGraspNetWorkspace(BaseWorkspace):
    mode = "eval"

    def _run(self) -> dict:
        self.logger.info("eval workspace skeleton ready")
        return self.summary()
