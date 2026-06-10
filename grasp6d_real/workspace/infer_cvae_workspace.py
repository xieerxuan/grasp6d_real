from __future__ import annotations

from grasp6d_real.workspace.base_workspace import BaseWorkspace


class InferCVAEWorkspace(BaseWorkspace):
    mode = "infer"

    def _run(self) -> dict:
        self.logger.info("infer workspace skeleton ready")
        return self.summary()
