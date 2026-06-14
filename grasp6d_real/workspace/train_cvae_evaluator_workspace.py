from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import BatchSampler, ConcatDataset, DataLoader, Subset

from grasp6d_real.dataset import BalancedEvaluatorDataset, EvaluatorDataset, GeneratedEvaluatorDataset, grasp_batch_collate
from grasp6d_real.model.evaluator import CVAEGraspEvaluator, EvaluatorLoss
from grasp6d_real.workspace.base_workspace import BaseWorkspace


class ShardBatchSampler(BatchSampler):
    """Batch sampler that randomizes shard order while keeping reads local."""

    def __init__(
        self,
        dataset: EvaluatorDataset,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self._groups = self._build_groups()

    def _build_groups(self) -> list[list[int]]:
        groups_by_shard: dict[tuple[int, str], list[int]] = {}
        for index, record in enumerate(self.dataset.records):
            groups_by_shard.setdefault((int(record.shard_id), record.shard_path), []).append(index)
        return [groups_by_shard[key] for key in sorted(groups_by_shard)]

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        group_order = np.arange(len(self._groups))
        if self.shuffle:
            rng.shuffle(group_order)

        for group_index in group_order:
            indices = list(self._groups[int(group_index)])
            if self.shuffle:
                rng.shuffle(indices)
            batch: list[int] = []
            for index in indices:
                batch.append(int(index))
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
            if batch and not self.drop_last:
                yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return sum(len(group) // self.batch_size for group in self._groups)
        return sum(math.ceil(len(group) / self.batch_size) for group in self._groups)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class BalancedEvaluatorBatchSampler(BatchSampler):
    """Balanced batch sampler with shard-local reads inside each source dataset."""

    def __init__(
        self,
        dataset: BalancedEvaluatorDataset,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return math.ceil(len(self.dataset) / self.batch_size)

    @staticmethod
    def _groups_for_dataset(dataset) -> list[list[int]]:
        records = getattr(dataset, "records", None)
        if not records:
            return [list(range(len(dataset)))]

        groups_by_shard: dict[tuple[int, str], list[int]] = {}
        for index, record in enumerate(records):
            shard_id = int(getattr(record, "shard_id"))
            shard_path = str(getattr(record, "shard_path"))
            groups_by_shard.setdefault((shard_id, shard_path), []).append(index)
        return [groups_by_shard[key] for key in sorted(groups_by_shard)]

    def _ordered_source_indices(self, *, source: int, count: int, rng: np.random.Generator) -> list[int]:
        if count <= 0:
            return []

        source_dataset = self.dataset.source_dataset(source)
        groups = self._groups_for_dataset(source_dataset)
        output: list[int] = []
        while len(output) < count:
            group_order = np.arange(len(groups))
            if self.shuffle:
                rng.shuffle(group_order)
            for group_index in group_order:
                indices = list(groups[int(group_index)])
                if self.shuffle:
                    rng.shuffle(indices)
                output.extend(indices)
                if len(output) >= count:
                    break
        return output[:count]

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        virtual_indices = list(range(len(self.dataset)))
        if self.drop_last:
            virtual_indices = virtual_indices[: len(virtual_indices) // self.batch_size * self.batch_size]

        sources_by_virtual = [self.dataset.source_for_virtual_index(index) for index in virtual_indices]
        source_counts = {
            source: sources_by_virtual.count(source)
            for source in set(sources_by_virtual)
        }
        source_indices = {
            source: self._ordered_source_indices(source=source, count=count, rng=rng)
            for source, count in source_counts.items()
        }
        source_cursors = {source: 0 for source in source_indices}

        for batch_start in range(0, len(virtual_indices), self.batch_size):
            batch_sources = sources_by_virtual[batch_start : batch_start + self.batch_size]
            if len(batch_sources) < self.batch_size and self.drop_last:
                break

            batch: list[int] = []
            for source in batch_sources:
                cursor = source_cursors[source]
                sample_index = source_indices[source][cursor]
                source_cursors[source] = cursor + 1
                batch.append(self.dataset.encode_source_index(source=source, sample_index=sample_index))
            yield batch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class TrainCVAEEvaluatorWorkspace(BaseWorkspace):
    mode = "train"

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self.device = torch.device(str(cfg.workspace.get("device", "cpu")))
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.model: CVAEGraspEvaluator | None = None
        self.criterion: EvaluatorLoss | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler._LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        self.train_loader: DataLoader | None = None
        self.val_loader: DataLoader | None = None
        self.best_metric = math.inf if str(self.cfg.checkpoint.get("mode", "min")).lower() == "min" else -math.inf
        self.best_epoch: int | None = None
        self.global_step = 0
        self.start_epoch = 1
        self.total_train_steps = 0
        self.wandb_run: Any | None = None
        self.resume_checkpoint_path: Path | None = None
        self.wandb_run_id_path = self.output_dir / "wandb_run_id.txt"
        self._tqdm_unavailable_warned = False

    def setup(self) -> None:
        self._prepare_output_dir()
        super().setup()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._build_components()
        self._setup_wandb()
        if self.resume_checkpoint_path is not None:
            self._load_checkpoint(self.resume_checkpoint_path)

    def _prepare_output_dir(self) -> None:
        checkpoint_cfg = self.cfg.checkpoint
        overwrite = bool(checkpoint_cfg.get("overwrite", False))
        if overwrite:
            if self.output_dir.exists():
                self.logger.info("checkpoint.overwrite=true; removing existing output_dir=%s", self.output_dir)
                shutil.rmtree(self.output_dir)
            return

        resume_path = checkpoint_cfg.get("resume_path")
        if resume_path:
            self.resume_checkpoint_path = Path(str(resume_path)).expanduser()
            return

        has_content = self.output_dir.exists() and any(self.output_dir.iterdir())
        latest_checkpoint = self.checkpoint_dir / "latest.pt"
        if latest_checkpoint.is_file():
            self.resume_checkpoint_path = latest_checkpoint
            return

        if has_content:
            raise FileExistsError(
                f"output_dir already has content but no checkpoint was found at {latest_checkpoint}. "
                "Set checkpoint.overwrite=true to delete it and train from scratch, or set "
                "checkpoint.resume_path to an explicit checkpoint."
            )

    def _logging_cfg(self) -> DictConfig:
        logging_cfg = self.cfg.get("logging")
        return logging_cfg if isinstance(logging_cfg, DictConfig) else OmegaConf.create({})

    def _progress_enabled(self) -> bool:
        return bool(self._logging_cfg().get("progress_bar", True))

    def _setup_wandb(self) -> None:
        wandb_cfg = self._logging_cfg().get("wandb", {})
        if not bool(wandb_cfg.get("enabled", False)):
            return

        try:
            import wandb
        except ImportError as exc:
            raise ImportError(
                "wandb logging is enabled, but the wandb package is not installed. "
                "Install wandb or run with logging.wandb.enabled=false."
            ) from exc

        init_kwargs: dict[str, Any] = {
            "project": str(wandb_cfg.get("project", "grasp6d-real")),
            "name": str(wandb_cfg.get("name", self.name)),
            "dir": str(self.output_dir),
            "config": OmegaConf.to_container(self.cfg, resolve=True),
        }
        entity = wandb_cfg.get("entity")
        if entity:
            init_kwargs["entity"] = str(entity)
        mode = wandb_cfg.get("mode")
        if mode:
            init_kwargs["mode"] = str(mode)
        tags = wandb_cfg.get("tags")
        if tags:
            init_kwargs["tags"] = list(tags)
        run_id = wandb_cfg.get("id")
        if not run_id and self.wandb_run_id_path.is_file():
            run_id = self.wandb_run_id_path.read_text(encoding="utf-8").strip()
        if run_id:
            init_kwargs["id"] = str(run_id)
            init_kwargs["resume"] = str(wandb_cfg.get("resume", "allow"))
        console = self._normalize_wandb_console(wandb_cfg.get("console", "off"))
        if console:
            settings_cls = getattr(wandb, "Settings", None)
            if settings_cls is not None:
                init_kwargs["settings"] = settings_cls(console=console)

        self.wandb_run = wandb.init(**init_kwargs)
        active_run_id = getattr(self.wandb_run, "id", None) if self.wandb_run is not None else None
        if active_run_id:
            self.wandb_run_id_path.write_text(str(active_run_id), encoding="utf-8")
        if self.wandb_run is not None:
            self.wandb_run.define_metric("global_step")
            self.wandb_run.define_metric("epoch")
            self.wandb_run.define_metric("train/*", step_metric="global_step")
            self.wandb_run.define_metric("val/*", step_metric="epoch")
            self.wandb_run.define_metric("monitor/*", step_metric="epoch")
        self.logger.info("wandb logging enabled project=%s name=%s", init_kwargs["project"], init_kwargs["name"])

    @staticmethod
    def _normalize_wandb_console(value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return "auto" if value else "off"

        console = str(value).strip()
        if not console:
            return None

        normalized = console.lower()
        aliases = {
            "false": "off",
            "0": "off",
            "no": "off",
            "none": "off",
            "null": "off",
            "true": "auto",
            "1": "auto",
            "yes": "auto",
        }
        normalized = aliases.get(normalized, normalized)
        valid_values = {"auto", "off", "wrap", "redirect", "wrap_raw", "wrap_emu"}
        if normalized not in valid_values:
            raise ValueError(
                "logging.wandb.console must be one of "
                f"{sorted(valid_values)}, or a boolean-compatible value; got {value!r}"
            )
        return normalized

    def _build_components(self) -> None:
        self.train_loader = self._build_dataloader(split="train", shuffle=True)
        self.val_loader = self._build_dataloader(split="val", shuffle=False)
        self.model = self._build_model().to(self.device)
        self.criterion = EvaluatorLoss(
            pos_weight=self.cfg.loss.get("pos_weight"),
            reduction=str(self.cfg.loss.get("reduction", "mean")),
        )
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

    def _evaluator_dataset(self, *, split: str, negative_ratio: float | None = None) -> EvaluatorDataset:
        train_cfg = self.cfg.train
        return EvaluatorDataset(
            processed_root=self.cfg.dataset.get("processed_root", "data/graspnet_pointcloud"),
            split=split,
            camera=self.cfg.dataset.get("camera"),
            seed=int(self.cfg.workspace.get("seed", 0)),
            max_cached_shards=int(train_cfg.get("max_cached_shards", 2)),
            negative_ratio=float(self.cfg.dataset.get("negative_ratio", 0.5) if negative_ratio is None else negative_ratio),
            hard_negative_ratio=float(self.cfg.dataset.get("hard_negative_ratio", 0.5)),
            translation_noise_scale=float(self.cfg.dataset.get("translation_noise_scale", 0.015)),
            rotation_noise_scale=float(self.cfg.dataset.get("rotation_noise_scale", 0.35)),
            min_negative_translation=float(self.cfg.dataset.get("min_negative_translation", 0.01)),
            score_positive_threshold=float(self.cfg.dataset.get("score_positive_threshold", 0.0)),
        )

    def _build_base_dataset(self, *, split: str):
        train_cfg = self.cfg.train
        dataset_split = split
        if bool(train_cfg.get("overfit", False)) and split == "val":
            dataset_split = str(train_cfg.get("overfit_split", "train"))
        dataset = self._build_balanced_or_base_dataset(split=split, dataset_split=dataset_split)
        if bool(train_cfg.get("overfit", False)):
            limit = max(int(train_cfg.get("overfit_num_samples", 16)), 1)
            dataset = Subset(dataset, list(range(min(len(dataset), limit))))
        return dataset

    def _build_generated_dataset(self, *, split: str, dataset_split: str, label_filter: str = "all") -> GeneratedEvaluatorDataset:
        generated_cfg = self.cfg.dataset.get("generated", {})
        generated_root = generated_cfg.get("root")
        if not generated_root:
            raise ValueError("dataset.generated.enabled=true requires dataset.generated.root")
        max_samples = generated_cfg.get("max_samples")
        if split != "train":
            max_samples = generated_cfg.get("val_max_samples", max_samples)
        return GeneratedEvaluatorDataset(
            generated_root=generated_root,
            split=str(generated_cfg.get("split", dataset_split)),
            camera=self.cfg.dataset.get("camera"),
            label_filter=label_filter,
            max_samples=None if max_samples is None else int(max_samples),
            max_cached_shards=int(self.cfg.train.get("max_cached_shards", 2)),
        )

    def _build_balanced_or_base_dataset(self, *, split: str, dataset_split: str):
        generated_cfg = self.cfg.dataset.get("generated", {})
        base_dataset = self._evaluator_dataset(split=dataset_split)
        if not bool(generated_cfg.get("enabled", False)):
            return base_dataset
        if split != "train" and not bool(generated_cfg.get("include_in_val", False)):
            return base_dataset

        balanced_cfg = generated_cfg.get("balanced", {})
        use_balanced = bool(balanced_cfg.get("enabled", True)) and split == "train"
        if not use_balanced:
            generated_dataset = self._build_generated_dataset(split=split, dataset_split=dataset_split)
            self.logger.warning(
                "dataset.generated.enabled=true with balanced disabled; using length-proportional ConcatDataset"
            )
            return ConcatDataset([base_dataset, generated_dataset])

        generated_dataset = self._build_generated_dataset(split=split, dataset_split=dataset_split, label_filter="negative")
        positive_dataset = self._evaluator_dataset(split=dataset_split, negative_ratio=0.0)
        synthetic_negative_dataset = self._evaluator_dataset(split=dataset_split, negative_ratio=1.0)
        epoch_size = balanced_cfg.get("epoch_size")
        generated_negative_fraction = float(balanced_cfg.get("generated_negative_fraction", 0.5))
        synthetic_negative_fraction = float(
            balanced_cfg.get("synthetic_negative_fraction", 1.0 - generated_negative_fraction)
        )
        if not math.isclose(generated_negative_fraction + synthetic_negative_fraction, 1.0, rel_tol=1.0e-6, abs_tol=1.0e-6):
            raise ValueError(
                "dataset.generated.balanced synthetic_negative_fraction and generated_negative_fraction "
                f"must sum to 1.0, got {synthetic_negative_fraction} + {generated_negative_fraction}"
            )
        dataset = BalancedEvaluatorDataset(
            positive_dataset=positive_dataset,
            synthetic_negative_dataset=synthetic_negative_dataset,
            generated_negative_dataset=generated_dataset,
            epoch_size=None if epoch_size is None else int(epoch_size),
            positive_fraction=float(balanced_cfg.get("positive_fraction", 0.5)),
            generated_negative_fraction=generated_negative_fraction,
            seed=int(self.cfg.workspace.get("seed", 0)),
        )
        self.logger.info(
            "using balanced generated evaluator dataset split=%s epoch_size=%d positive_fraction=%.3f "
            "generated_negative_fraction=%.3f generated_samples=%d",
            split,
            len(dataset),
            dataset.positive_fraction,
            dataset.generated_negative_fraction,
            len(generated_dataset),
        )
        return dataset

    def _build_dataloader(self, *, split: str, shuffle: bool) -> DataLoader:
        train_cfg = self.cfg.train
        dataset = self._build_base_dataset(split=split)
        use_shard_batch_sampler = (
            bool(train_cfg.get("shard_batch_sampler", True))
            and not bool(train_cfg.get("overfit", False))
            and isinstance(dataset, EvaluatorDataset)
        )
        use_balanced_batch_sampler = (
            bool(train_cfg.get("shard_batch_sampler", True))
            and not bool(train_cfg.get("overfit", False))
            and isinstance(dataset, BalancedEvaluatorDataset)
        )
        num_workers = int(train_cfg.num_workers)
        dataloader_kwargs = {
            "num_workers": num_workers,
            "collate_fn": grasp_batch_collate,
            "persistent_workers": bool(train_cfg.get("persistent_workers", False)) and num_workers > 0,
        }
        if use_shard_batch_sampler:
            batch_sampler = ShardBatchSampler(
                dataset,
                batch_size=int(train_cfg.batch_size),
                shuffle=shuffle,
                seed=int(self.cfg.workspace.get("seed", 0)) + (0 if split == "train" else 100000),
                drop_last=False,
            )
            return DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                **dataloader_kwargs,
            )

        if use_balanced_batch_sampler:
            batch_sampler = BalancedEvaluatorBatchSampler(
                dataset,
                batch_size=int(train_cfg.batch_size),
                shuffle=shuffle,
                seed=int(self.cfg.workspace.get("seed", 0)) + (0 if split == "train" else 100000),
                drop_last=False,
            )
            return DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                **dataloader_kwargs,
            )

        return DataLoader(
            dataset,
            batch_size=int(train_cfg.batch_size),
            shuffle=bool(
                shuffle
                and not bool(train_cfg.get("overfit", False))
                and not isinstance(dataset, BalancedEvaluatorDataset)
            ),
            drop_last=False,
            **dataloader_kwargs,
        )

    def _build_model(self) -> CVAEGraspEvaluator:
        encoder = instantiate(self.cfg.model.encoder)
        return CVAEGraspEvaluator(
            encoder=encoder,
            hidden_dims=self.cfg.model.get("hidden_dims", [256, 256, 128]),
            dropout=float(self.cfg.model.get("dropout", 0.1)),
            grasp_dim=int(self.cfg.model.get("grasp_dim", 10)),
            gripper_depth=float(self.cfg.model.get("gripper_depth", 0.02)),
            gripper_height=float(self.cfg.model.get("gripper_height", 0.02)),
            gripper_num_points=int(self.cfg.model.get("gripper_num_points", 128)),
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

    @staticmethod
    def _binary_auc(labels: torch.Tensor, scores: torch.Tensor) -> float:
        labels = labels.detach().to(dtype=torch.float32).reshape(-1)
        scores = scores.detach().to(dtype=torch.float32).reshape(-1)
        positive_scores = scores[labels == 1]
        negative_scores = scores[labels == 0]
        if positive_scores.numel() == 0 or negative_scores.numel() == 0:
            return float("nan")

        pairwise = positive_scores[:, None] - negative_scores[None, :]
        wins = (pairwise > 0).to(dtype=torch.float32)
        ties = (pairwise == 0).to(dtype=torch.float32) * 0.5
        return float((wins + ties).mean().item())

    def _forward_batch(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        assert self.model is not None
        assert self.criterion is not None
        output = self.model(batch["points"], batch["grasp"])
        loss_output = self.criterion(output.logits, batch["label"])
        pred_label = (output.scores >= 0.5).to(dtype=batch["label"].dtype)
        accuracy = (pred_label == batch["label"]).to(dtype=torch.float32).mean()
        positive_rate = batch["label"].to(dtype=torch.float32).mean()
        auc = torch.tensor(
            self._binary_auc(batch["label"], output.scores),
            dtype=output.scores.dtype,
            device=output.scores.device,
        )
        return {
            "loss": loss_output.loss,
            "bce_loss": loss_output.bce_loss,
            "accuracy": accuracy,
            "positive_rate": positive_rate,
            "auc": auc,
            "score_mean": output.scores.mean(),
        }

    @staticmethod
    def _mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
        if not metrics:
            return {}
        keys = metrics[0].keys()
        output: dict[str, float] = {}
        for key in keys:
            values = [item[key] for item in metrics if not math.isnan(item[key])]
            output[key] = float(sum(values) / len(values)) if values else float("nan")
        return output

    def _make_epoch_progress(self, *, epoch: int, total_batches: int):
        if not self._progress_enabled():
            return None

        try:
            from tqdm import tqdm
        except ImportError:
            if not self._tqdm_unavailable_warned:
                self.logger.warning("tqdm is not installed; progress bar is disabled")
                self._tqdm_unavailable_warned = True
            return None

        max_epochs = int(self.cfg.train.max_epochs)
        return tqdm(
            total=total_batches,
            desc=f"epoch {epoch}/{max_epochs}",
            dynamic_ncols=True,
            leave=True,
            position=0,
            file=sys.stdout,
            mininterval=0.5,
            ascii=True,
        )

    @staticmethod
    def _format_live_progress(phase: str, metrics: dict[str, float], *, global_step: int) -> str:
        prefix = "tr" if phase == "train" else "val"
        parts = [
            f"{prefix}_loss={metrics.get(f'{phase}/loss', float('nan')):.5f}",
            f"acc={metrics.get(f'{phase}/accuracy', float('nan')):.4f}",
            f"auc={metrics.get(f'{phase}/auc', float('nan')):.4f}",
            f"pos={metrics.get(f'{phase}/positive_rate', float('nan')):.4f}",
            f"score={metrics.get(f'{phase}/score_mean', float('nan')):.4f}",
        ]
        if phase == "train":
            parts.append(f"lr={metrics.get('train/lr', float('nan')):.2e}")
            parts.append(f"step={global_step}")
        return " ".join(parts)

    def _update_live_progress(
        self,
        progress: Any | None,
        *,
        phase: str,
        batch_idx: int,
        total_batches: int,
        metrics: list[dict[str, float]],
    ) -> None:
        if progress is None:
            return
        if progress.total is not None and progress.n >= progress.total:
            return

        log_interval = max(int(self.cfg.train.get("log_interval", 1)), 1)
        if batch_idx % log_interval != 0 and batch_idx != total_batches:
            return

        progress.set_postfix_str(
            self._format_live_progress(phase, self._mean_metrics(metrics), global_step=self.global_step),
            refresh=True,
        )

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
        if math.isfinite(best_metric):
            parts.append(f"best={best_metric:.6f}")
        else:
            parts.append("best=n/a")
        return " ".join(parts)

    def _wandb_log(self, metrics: dict[str, float], *, step: int | None = None) -> None:
        if self.wandb_run is None:
            return
        self.wandb_run.log(metrics, step=step)

    def _run_epoch(self, loader: DataLoader, *, train: bool, epoch: int, progress: Any | None = None) -> dict[str, float]:
        assert self.model is not None
        assert self.optimizer is not None
        phase = "train" if train else "val"
        self.model.train(mode=train)
        metrics: list[dict[str, float]] = []
        batch_sampler = getattr(loader, "batch_sampler", None)
        if isinstance(batch_sampler, (ShardBatchSampler, BalancedEvaluatorBatchSampler)):
            batch_sampler.set_epoch(epoch)
        loader_dataset = getattr(loader, "dataset", None)
        if hasattr(loader_dataset, "set_epoch"):
            loader_dataset.set_epoch(epoch)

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
                f"{phase}/bce_loss": float(losses["bce_loss"].detach().item()),
                f"{phase}/accuracy": float(losses["accuracy"].detach().item()),
                f"{phase}/positive_rate": float(losses["positive_rate"].detach().item()),
                f"{phase}/auc": float(losses["auc"].detach().item()),
                f"{phase}/score_mean": float(losses["score_mean"].detach().item()),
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
                    "epoch=%d step=%d %s loss=%.6f acc=%.4f auc=%s pos=%.4f score=%.4f lr=%.8f",
                    epoch,
                    self.global_step,
                    phase,
                    metric[f"{phase}/loss"],
                    metric[f"{phase}/accuracy"],
                    f"{metric[f'{phase}/auc']:.4f}" if not math.isnan(metric[f"{phase}/auc"]) else "nan",
                    metric[f"{phase}/positive_rate"],
                    metric[f"{phase}/score_mean"],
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

        try:
            for epoch in range(self.start_epoch, max_epochs + 1):
                run_validation = epoch % val_interval == 0
                total_batches = len(self.train_loader) + (len(self.val_loader) if run_validation else 0)
                progress = self._make_epoch_progress(epoch=epoch, total_batches=total_batches)
                try:
                    train_metrics = self._run_epoch(self.train_loader, train=True, epoch=epoch, progress=progress)
                    last_train_metrics = train_metrics
                    combined_metrics = {"epoch": float(epoch), **train_metrics}

                    if run_validation:
                        val_metrics = self._run_epoch(self.val_loader, train=False, epoch=epoch, progress=progress)
                        last_val_metrics = val_metrics
                        combined_metrics.update(val_metrics)
                        monitor_value = float(val_metrics[monitor_name])
                    else:
                        monitor_value = float(train_metrics.get("train/loss", 0.0))

                    self._write_metrics(combined_metrics)
                    self._save_epoch_checkpoints(epoch=epoch, metrics=combined_metrics)

                    if run_validation and self._monitor_improved(monitor_value):
                        self.best_metric = monitor_value
                        self.best_epoch = epoch
                        self._save_checkpoint("best.pt", epoch=epoch, metrics=combined_metrics)

                    wandb_metrics = {
                        **combined_metrics,
                        "global_step": float(self.global_step),
                        "monitor/value": monitor_value,
                        "monitor/best": float(self.best_metric),
                    }
                    if self.best_epoch is not None:
                        wandb_metrics["monitor/best_epoch"] = float(self.best_epoch)
                    self._wandb_log(wandb_metrics, step=self.global_step)

                    if progress is not None:
                        progress.set_postfix_str(
                            self._format_epoch_progress(
                                train_metrics=last_train_metrics,
                                val_metrics=last_val_metrics if run_validation else {},
                                best_metric=self.best_metric,
                            ),
                            refresh=False,
                        )
                        progress.close()
                    else:
                        self.logger.info(
                            "epoch=%d train_loss=%.6f val_loss=%s best=%s",
                            epoch,
                            train_metrics.get("train/loss", float("nan")),
                            f"{last_val_metrics.get('val/loss', float('nan')):.6f}" if last_val_metrics else "n/a",
                            f"{self.best_metric:.6f}" if math.isfinite(self.best_metric) else "n/a",
                        )
                except Exception:
                    if progress is not None:
                        progress.close()
                    raise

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
        finally:
            if self.wandb_run is not None:
                self.wandb_run.finish()
                self.wandb_run = None
