from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from grasp6d_real.model.diffusion import DDPMNoiseSchedule, DiffusionGraspSampler, DiffusionLoss, GraspNormalizer
from grasp6d_real.workspace.diffusion_normalization import load_or_build_grasp_normalizer
from grasp6d_real.workspace.train_cvae_sampler_workspace import ShardBatchSampler, TrainCVAESamplerWorkspace


class TrainDiffusionSamplerWorkspace(TrainCVAESamplerWorkspace):
    """Training workspace for the 10D conditional diffusion grasp sampler."""

    mode = "train"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.model: DiffusionGraspSampler | None = None
        self.normalizer: GraspNormalizer | None = None
        self.normalization_path = self.output_dir / "normalization.json"

    def _build_components(self) -> None:
        self.train_loader = self._build_dataloader(split="train", shuffle=True)
        self.val_loader = self._build_dataloader(split="val", shuffle=False)
        assert self.train_loader is not None
        self.normalizer = self._load_or_build_normalizer(self.train_loader)
        self.model = self._build_model().to(self.device)
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

    def _load_or_build_normalizer(self, train_loader: DataLoader) -> GraspNormalizer:
        stats_path = self._resolve_normalization_path()
        normalizer = load_or_build_grasp_normalizer(
            stats_path=stats_path,
            dataloader=train_loader,
            normalization_cfg=self.cfg.algorithm.normalization,
            grasp_key="grasp",
            dtype=torch.float32,
        )
        if stats_path != self.normalization_path:
            normalizer.save(self.normalization_path)
        self.logger.info("diffusion normalization stats=%s", self.normalization_path)
        return normalizer

    def _resolve_normalization_path(self) -> Path:
        if self.normalization_path.is_file():
            return self.normalization_path

        if self.resume_checkpoint_path is None:
            return self.normalization_path

        resume_output_dir = self.resume_checkpoint_path.expanduser().resolve().parent.parent
        resume_normalization_path = resume_output_dir / "normalization.json"
        if resume_normalization_path.is_file():
            return resume_normalization_path
        return self.normalization_path

    def _build_model(self) -> DiffusionGraspSampler:
        assert self.normalizer is not None
        encoder = instantiate(self.cfg.model.encoder)
        schedule = DDPMNoiseSchedule(
            num_train_timesteps=int(self.cfg.algorithm.diffusion.get("num_train_timesteps", 1000)),
            beta_schedule=str(self.cfg.algorithm.diffusion.get("beta_schedule", "cosine")),
        )
        criterion = DiffusionLoss(
            schedule=schedule,
            normalizer=self.normalizer,
            prediction_type=str(self.cfg.algorithm.diffusion.get("prediction_type", "epsilon")),
            width_min=float(self.cfg.algorithm.grasp_repr.width_range[0]),
            width_max=float(self.cfg.algorithm.grasp_repr.width_range[1]),
            gripper_depth=float(self.cfg.algorithm.grasp_repr.get("gripper_depth", 0.02)),
            gripper_height=float(self.cfg.algorithm.grasp_repr.get("gripper_height", 0.02)),
        )
        return DiffusionGraspSampler(
            encoder=encoder,
            schedule=schedule,
            normalizer=self.normalizer,
            criterion=criterion,
            grasp_dim=int(self.cfg.model.get("grasp_dim", 10)),
            time_embedding_dim=int(self.cfg.model.get("time_embedding_dim", 128)),
            grasp_embedding_dim=int(self.cfg.model.get("grasp_embedding_dim", 128)),
            denoiser_hidden_dims=self.cfg.model.get("denoiser_hidden_dims", [1024, 512, 512, 256]),
            dropout=float(self.cfg.model.get("dropout", 0.0)),
            width_min=float(self.cfg.algorithm.grasp_repr.width_range[0]),
            width_max=float(self.cfg.algorithm.grasp_repr.width_range[1]),
            gripper_depth=float(self.cfg.algorithm.grasp_repr.get("gripper_depth", 0.02)),
            gripper_height=float(self.cfg.algorithm.grasp_repr.get("gripper_height", 0.02)),
        )

    def _forward_batch(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        assert self.model is not None
        output = self.model(batch["points"], grasp=batch["grasp"])
        loss_output = output.loss_output
        eps_mse_weight = float(self.cfg.loss.get("eps_mse_weight", 1.0))
        loss = eps_mse_weight * output.loss

        x0_control_point_weight = float(self.cfg.loss.get("x0_control_point_weight", 0.0))
        if x0_control_point_weight > 0.0:
            loss = loss + x0_control_point_weight * loss_output.control_point_distance_x0

        return {
            "loss": loss,
            "eps_mse": loss_output.eps_mse,
            "x0_l1": loss_output.x0_l1,
            "translation_l1_x0": loss_output.translation_l1_x0,
            "width_l1_x0": loss_output.width_l1_x0,
            "control_point_distance_x0": loss_output.control_point_distance_x0,
        }

    @staticmethod
    def _format_live_progress(phase: str, metrics: dict[str, float], *, global_step: int) -> str:
        prefix = "tr" if phase == "train" else "val"
        parts = [
            f"{prefix}_loss={metrics.get(f'{phase}/loss', float('nan')):.5f}",
            f"eps={metrics.get(f'{phase}/eps_mse', float('nan')):.5f}",
            f"x0={metrics.get(f'{phase}/x0_l1', float('nan')):.5f}",
            f"cp={metrics.get(f'{phase}/control_point_distance_x0', float('nan')):.5f}",
            f"t={metrics.get(f'{phase}/translation_l1_x0', float('nan')):.5f}",
            f"w={metrics.get(f'{phase}/width_l1_x0', float('nan')):.5f}",
        ]
        if phase == "train":
            parts.append(f"lr={metrics.get('train/lr', float('nan')):.2e}")
            parts.append(f"step={global_step}")
        return " ".join(parts)

    def _run_epoch(self, loader: DataLoader, *, train: bool, epoch: int, progress: Any | None = None) -> dict[str, float]:
        assert self.model is not None
        assert self.optimizer is not None
        phase = "train" if train else "val"
        self.model.train(mode=train)
        metrics: list[dict[str, float]] = []
        batch_sampler = getattr(loader, "batch_sampler", None)
        if isinstance(batch_sampler, ShardBatchSampler):
            batch_sampler.set_epoch(epoch)

        total_batches = len(loader)
        for batch_idx, raw_batch in enumerate(loader, start=1):
            batch = self._move_batch_to_device(raw_batch, self.device)
            if train:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(train):
                losses = self._forward_batch(batch)
                loss = losses["loss"]
                if train:
                    loss.backward()
                    grad_clip_norm = self.cfg.train.get("grad_clip_norm")
                    if grad_clip_norm is not None and float(grad_clip_norm) > 0.0:
                        clip_grad_norm_(self.model.parameters(), max_norm=float(grad_clip_norm))
                    self.optimizer.step()
                    self.global_step += 1
                    self._scheduler_step_batch()

            metric = {
                f"{phase}/loss": float(losses["loss"].detach().item()),
                f"{phase}/eps_mse": float(losses["eps_mse"].detach().item()),
                f"{phase}/x0_l1": float(losses["x0_l1"].detach().item()),
                f"{phase}/translation_l1_x0": float(losses["translation_l1_x0"].detach().item()),
                f"{phase}/width_l1_x0": float(losses["width_l1_x0"].detach().item()),
                f"{phase}/control_point_distance_x0": float(losses["control_point_distance_x0"].detach().item()),
            }
            if train:
                metric["train/lr"] = float(self.optimizer.param_groups[0]["lr"])
            metrics.append(metric)

            if train:
                self._wandb_log({"global_step": float(self.global_step), "epoch": float(epoch), **metric}, step=self.global_step)

            if progress is not None:
                progress.update(1)
            self._update_live_progress(
                progress,
                phase=phase,
                batch_idx=batch_idx,
                total_batches=total_batches,
                metrics=metrics,
            )

            if progress is None and train and batch_idx % int(self.cfg.train.log_interval) == 0:
                self.logger.info(
                    "epoch=%d step=%d %s loss=%.6f eps=%.6f x0=%.6f cp=%.6f t_l1=%.6f w_l1=%.6f lr=%.8f",
                    epoch,
                    self.global_step,
                    phase,
                    metric[f"{phase}/loss"],
                    metric[f"{phase}/eps_mse"],
                    metric[f"{phase}/x0_l1"],
                    metric[f"{phase}/control_point_distance_x0"],
                    metric[f"{phase}/translation_l1_x0"],
                    metric[f"{phase}/width_l1_x0"],
                    metric["train/lr"],
                )

        return self._mean_metrics(metrics)

    @staticmethod
    def _format_epoch_progress(
        *,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
        best_metric: float,
    ) -> str:
        parts = [f"train_loss={train_metrics.get('train/loss', float('nan')):.6f}"]
        if val_metrics:
            parts.append(f"val_loss={val_metrics.get('val/loss', float('nan')):.6f}")
            parts.append(f"val_cp={val_metrics.get('val/control_point_distance_x0', float('nan')):.6f}")
        if math.isfinite(best_metric):
            parts.append(f"best={best_metric:.6f}")
        else:
            parts.append("best=n/a")
        return " ".join(parts)
