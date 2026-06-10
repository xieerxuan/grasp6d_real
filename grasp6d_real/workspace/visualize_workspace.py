from __future__ import annotations

from grasp6d_real.workspace.base_workspace import BaseWorkspace


class VisualizeWorkspace(BaseWorkspace):
    mode = "visualize"

    def _run(self) -> dict:
        self.logger.info("visualization workspace skeleton ready")
        return self.summary()
