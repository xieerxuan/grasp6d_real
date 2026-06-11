from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Subset

from grasp6d_real.dataset import CVAESamplerDataset, grasp_batch_collate
from grasp6d_real.model.cvae import CVAELoss, CVAESampler
from grasp6d_real.workspace.base_workspace import BaseWorkspace


class TrainCVAESamplerWorkspace(BaseWorkspace):
    mode = "train"

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self.device = torch.device(str(cfg.workspace.get("device", "cpu")))
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.model: CVAESampler | None = None
        self.criterion: CVAELoss | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler._LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        self.train_loader: DataLoader | None = None
        self.val_loader: DataLoader | None = None
        self.best_metric = math.inf if str(self.cfg.checkpoint.get("mode", "min")).lower() == "min" else -math.inf
        self.best_epoch: int | None = None
        self.global_step = 0
        self.start_epoch = 1
        self.total_train_steps = 0

    def setup(self) -> None:
        super().setup()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._build_components()
        resume_path = self.cfg.checkpoint.get("resume_path")
        if resume_path:
            self._load_checkpoint(Path(str(resume_path)))

    def _build_components(self) -> None:
        self.train_loader = self._build_dataloader(split="train", shuffle=True)
        self.val_loader = self._build_dataloader(split="val", shuffle=False)
        self.model = self._build_model().to(self.device)
        self.criterion = CVAELoss(
            kl_weight=float(self.cfg.loss.get("kl_weight", 1.0)),
            reconstruction_reduction=str(self.cfg.loss.get("reconstruction_reduction", "mean")),
            reconstruction_loss_type=str(self.cfg.loss.get("reconstruction_loss_type", "l1")),
            smooth_l1_beta=float(self.cfg.loss.get("smooth_l1_beta", 0.01)),
        )
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

    def _build_dataloader(self, *, split: str, shuffle: bool) -> DataLoader:
        train_cfg = self.cfg.train
        dataset = CVAESamplerDataset(
            processed_root="data/graspnet_pointcloud",
            split=split,
            camera=self.cfg.dataset.get("camera"),
            seed=int(self.cfg.workspace.get("seed", 0)),
        )
        if bool(train_cfg.get("overfit", False)):
            limit = max(int(train_cfg.get("overfit_num_samples", 16)), 1)
            dataset = Subset(dataset, list(range(min(len(dataset), limit))))

        return DataLoader(
            dataset,
            batch_size=int(train_cfg.batch_size),
            shuffle=bool(shuffle and not bool(train_cfg.get("overfit", False))),
            num_workers=int(train_cfg.num_workers),
            collate_fn=grasp_batch_collate,
            drop_last=False,
        )

    def _build_model(self) -> CVAESampler:
        encoder = instantiate(self.cfg.model.encoder)
        return CVAESampler(
            encoder=encoder,
            latent_dim=int(self.cfg.model.latent_dim),
            grasp_dim=int(self.cfg.model.grasp_dim),
            posterior_hidden_dims=self.cfg.model.get("posterior_hidden_dims", [512, 256]),
            decoder_hidden_dims=self.cfg.model.get("decoder_hidden_dims", [512, 256]),
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        assert self.model is not None
        optimizer_name = str(self.cfg.optimizer.get("name", "adamw")).lower()
        lr = float(self.cfg.optimizer.lr)
        weight_decay = float(self.cfg.optimizer.get("weight_decay", 0.0))
        if optimizer_name == "adamw":
            return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        if optimizer_name == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        raise ValueError(f"unsupported optimizer {optimizer_name!r}")

    def _build_scheduler(
        self,
    ) -> torch.optim.lr_scheduler._LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
        assert self.optimizer is not None
        assert self.train_loader is not None
        scheduler_name = str(self.cfg.scheduler.get("name", "none")).lower()
        if scheduler_name in {"none", "null"}:
            return None
        if scheduler_name == "cosine":
            self.total_train_steps = max(len(self.train_loader) * int(self.cfg.train.max_epochs), 1)
            warmup_steps = max(int(self.cfg.scheduler.get("warmup_steps", 0)), 0)
            cosine_steps = max(self.total_train_steps - warmup_steps, 1)

            def lr_lambda(step: int) -> float:
                current_step = max(int(step), 0)
                if warmup_steps > 0 and current_step < warmup_steps:
                    return float(current_step + 1) / float(warmup_steps)
                cosine_step = min(max(current_step - warmup_steps, 0), cosine_steps)
                cosine_ratio = float(cosine_step) / float(cosine_steps)
                return 0.5 * (1.0 + math.cos(math.pi * cosine_ratio))

            return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        raise ValueError(f"unsupported scheduler {scheduler_name!r}")

    @staticmethod
    def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
        moved: dict[str, Any] = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                moved[key] = value.to(device=device)
            else:
                moved[key] = value
        return moved

    def _forward_batch(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        assert self.model is not None
        assert self.criterion is not None
        output = self.model(batch["points"], grasp=batch["grasp"])
        loss_output = self.criterion(
            output.grasp_pred,
            batch["grasp"],
            depth=batch["grasp_depth"],
            height=batch["grasp_height"],
            mu=output.mu,
            logvar=output.logvar,
        )
        return {
            "loss": loss_output.loss,
            "reconstruction_loss": loss_output.reconstruction_loss,
            "kl_loss": loss_output.kl_loss,
        }

    @staticmethod
    def _mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
        if not metrics:
            return {}
        keys = metrics[0].keys()
        return {key: float(sum(item[key] for item in metrics) / len(metrics)) for key in keys}

    def _run_epoch(self, loader: DataLoader, *, train: bool, epoch: int) -> dict[str, float]:
        assert self.model is not None
        assert self.optimizer is not None
        phase = "train" if train else "val"
        self.model.train(mode=train)
        metrics: list[dict[str, float]] = []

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
                f"{phase}/reconstruction_loss": float(losses["reconstruction_loss"].detach().item()),
                f"{phase}/kl_loss": float(losses["kl_loss"].detach().item()),
            }
            if train:
                metric["train/lr"] = float(self.optimizer.param_groups[0]["lr"])
            metrics.append(metric)

            if train and batch_idx % int(self.cfg.train.log_interval) == 0:
                self.logger.info(
                    "epoch=%d step=%d %s loss=%.6f recon=%.6f kl=%.6f lr=%.8f",
                    epoch,
                    self.global_step,
                    phase,
                    metric[f"{phase}/loss"],
                    metric[f"{phase}/reconstruction_loss"],
                    metric[f"{phase}/kl_loss"],
                    metric["train/lr"],
                )

        return self._mean_metrics(metrics)

    def _write_metrics(self, metrics: dict[str, float]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics, ensure_ascii=True) + "\n")

    def _scheduler_step_batch(self) -> None:
        if self.scheduler is None:
            return
        self.scheduler.step()

    def _monitor_improved(self, metric: float) -> bool:
        mode = str(self.cfg.checkpoint.get("mode", "min")).lower()
        if mode == "min":
            return metric < self.best_metric
        if mode == "max":
            return metric > self.best_metric
        raise ValueError(f"unsupported checkpoint mode {mode!r}")

    def _checkpoint_state(self, *, epoch: int, metrics: dict[str, float]) -> dict[str, Any]:
        assert self.model is not None
        assert self.optimizer is not None
        state = {
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "best_metric": float(self.best_metric),
            "best_epoch": self.best_epoch,
            "metrics": metrics,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.summary()["config"],
        }
        if self.scheduler is not None:
            state["scheduler"] = self.scheduler.state_dict()
        return state

    def _save_checkpoint(self, name: str, *, epoch: int, metrics: dict[str, float]) -> Path:
        path = self.checkpoint_dir / name
        torch.save(self._checkpoint_state(epoch=epoch, metrics=metrics), path)
        return path

    def _save_epoch_checkpoints(self, *, epoch: int, metrics: dict[str, float]) -> None:
        self._save_checkpoint("latest.pt", epoch=epoch, metrics=metrics)
        save_interval = int(self.cfg.train.get("save_interval", 0))
        if save_interval > 0 and epoch % save_interval == 0:
            self._save_checkpoint(f"epoch_{epoch:04d}.pt", epoch=epoch, metrics=metrics)

    def _load_checkpoint(self, checkpoint_path: Path) -> None:
        assert self.model is not None
        assert self.optimizer is not None
        path = checkpoint_path.expanduser()
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scheduler is not None and "scheduler" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.best_metric = float(checkpoint.get("best_metric", self.best_metric))
        self.best_epoch = checkpoint.get("best_epoch")
        self.global_step = int(checkpoint.get("global_step", 0))
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.logger.info("resumed checkpoint=%s epoch=%d", path, checkpoint["epoch"])

    def _run(self) -> dict[str, Any]:
        assert self.train_loader is not None
        assert self.val_loader is not None
        max_epochs = int(self.cfg.train.max_epochs)
        val_interval = max(int(self.cfg.train.get("val_interval", 1)), 1)
        monitor_name = str(self.cfg.checkpoint.get("monitor", "val/loss"))
        last_train_metrics: dict[str, float] = {}
        last_val_metrics: dict[str, float] = {}

        for epoch in range(self.start_epoch, max_epochs + 1):
            train_metrics = self._run_epoch(self.train_loader, train=True, epoch=epoch)
            last_train_metrics = train_metrics
            combined_metrics = {"epoch": float(epoch), **train_metrics}

            if epoch % val_interval == 0:
                val_metrics = self._run_epoch(self.val_loader, train=False, epoch=epoch)
                last_val_metrics = val_metrics
                combined_metrics.update(val_metrics)
                monitor_value = float(val_metrics[monitor_name])
            else:
                monitor_value = float(train_metrics.get("train/loss", 0.0))

            self._write_metrics(combined_metrics)
            self._save_epoch_checkpoints(epoch=epoch, metrics=combined_metrics)

            if last_val_metrics and self._monitor_improved(monitor_value):
                self.best_metric = monitor_value
                self.best_epoch = epoch
                self._save_checkpoint("best.pt", epoch=epoch, metrics=combined_metrics)

            self.logger.info(
                "epoch=%d train_loss=%.6f val_loss=%s best=%s",
                epoch,
                train_metrics.get("train/loss", float("nan")),
                f"{last_val_metrics.get('val/loss', float('nan')):.6f}" if last_val_metrics else "n/a",
                f"{self.best_metric:.6f}" if math.isfinite(self.best_metric) else "n/a",
            )

        summary = self.summary()
        summary["train"] = {
            "epochs": max_epochs,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "last_train_metrics": last_train_metrics,
            "last_val_metrics": last_val_metrics,
        }
        return summary
