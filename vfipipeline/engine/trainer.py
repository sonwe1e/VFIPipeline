from __future__ import annotations

import os
import random
import time
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from vfipipeline.config.schema import Config, SourceConfig
from vfipipeline.data import (
    DeterministicIndexSampler,
    DistributedEvalSampler,
    HierarchicalDistributedSampler,
    ManifestVfiDataset,
    SyntheticVfiDataset,
    collate_batch,
    validate_video_split_overlap,
)
from vfipipeline.engine.checkpoint import CheckpointManager, diff_configs
from vfipipeline.engine.artifacts import write_run_summary
from vfipipeline.engine.device import move_to_device
from vfipipeline.engine.ema import ModelEma
from vfipipeline.engine.eval_metrics import EvalMetricComputer
from vfipipeline.engine.freeze import FreezeScheduler
from vfipipeline.engine.metrics import charbonnier, gather_distributed_records, masked_charbonnier, masked_psnr, psnr, ssim, summarize
from vfipipeline.engine.optim import build_optimizer, build_scheduler
from vfipipeline.engine.preflight import run_preflight
from vfipipeline.losses import LossComputer
from vfipipeline.models import build_model, build_output_adapter, forward_model
from vfipipeline.runtime.backends import RuntimeState, create_backend
from vfipipeline.utils.logging import JsonlWriter, setup_logging
from vfipipeline.utils.seed import seed_everything
from vfipipeline.visualization import AsyncImageWriter


class Trainer:
    def __init__(self, cfg: Config, run_dir: Path) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.state = _runtime_state(cfg)
        _validate_distributed_env(self.state)
        self.backend = create_backend(cfg.runtime.device, cfg.runtime.amp_dtype)
        self.backend.set_device(self.state.local_rank)
        seed_everything(cfg.runtime.seed + self.state.rank)
        self.backend.seed_device(cfg.runtime.seed + self.state.rank)
        self.logger = setup_logging(run_dir, rank=self.state.rank)
        if self.state.distributed:
            torch.distributed.init_process_group(backend=self.backend.distributed_backend)
        self.model = build_model(cfg.model).to(self.backend.device)
        self.output_adapter = build_output_adapter(cfg.model.output_adapter)
        self.loss_computer = LossComputer(cfg.losses).to(self.backend.device)
        self.eval_metric_computer = EvalMetricComputer(cfg.eval_metrics).to(self.backend.device)
        self.freeze_strategy = _resolve_freeze_strategy(cfg.trainer.freeze_strategy, self.state.distributed)
        if self.state.distributed and cfg.trainer.freeze_schedules and self.freeze_strategy == "requires_grad":
            raise ValueError("trainer.freeze_strategy=requires_grad is not DDP-safe; use auto or grad_mask")
        self.freeze_scheduler = (
            FreezeScheduler(self.model, cfg.trainer.freeze_schedules, strategy=self.freeze_strategy)
            if cfg.trainer.freeze_schedules
            else None
        )
        if self.freeze_scheduler is not None:
            self.freeze_scheduler.apply(0)
            self.logger.info("freeze scheduler enabled with strategy=%s", self.freeze_strategy)
        self.optimizer = build_optimizer(self.model, cfg.optimizer)
        self.scheduler = build_scheduler(self.optimizer, cfg.scheduler)
        self.scaler = self.backend.create_grad_scaler()
        self.ema = ModelEma(self.model, decay=float(cfg.trainer.ema.get("decay", 0.999))) if cfg.trainer.ema.get("enabled", True) else None
        if self.state.distributed:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.state.local_rank] if self.backend.name in {"cuda", "npu"} else None,
                find_unused_parameters=cfg.runtime.find_unused_parameters,
                static_graph=cfg.runtime.static_graph,
            )
        self.checkpoints = CheckpointManager(run_dir, cfg.checkpoint.keep_last, cfg.checkpoint.monitor, cfg.checkpoint.mode)
        self.metrics = JsonlWriter(run_dir / "metrics.jsonl") if self.state.rank == 0 else None
        self.visuals = (
            AsyncImageWriter(
                run_dir / "visuals",
                cfg.logging.async_visual_queue,
                flow_max_magnitude=cfg.logging.flow_visual_max_magnitude,
            )
            if self.state.rank == 0
            else None
        )
        self.dataloader_step = 0
        self.optimizer_step = 0
        self.epoch = 0
        self.train_sampler: Any = None
        self._closed = False

    @property
    def global_step(self) -> int:
        return self.dataloader_step

    @global_step.setter
    def global_step(self, value: int) -> None:
        self.dataloader_step = value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.visuals:
            self.visuals.close()
        if self.state.distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def fit(self) -> None:
        self._validate_data_splits()
        train_loader, train_sampler = self._build_loader(train=True)
        self.train_sampler = train_sampler
        val_loader, _ = self._build_loader(train=False) if self.cfg.data.val_sources else (None, None)
        test_loader, _ = self._build_loader(train=False, split="test") if self.cfg.data.test_sources else (None, None)
        self._log_training_setup(train_loader, val_loader, test_loader)
        resume_state: dict[str, Any] | None = None
        if self.cfg.trainer.resume:
            resume_state = self.checkpoints.load(
                self.cfg.trainer.resume,
                self.model,
                self.optimizer,
                self.scheduler,
                self.scaler,
                self.ema,
                weights_only=self.cfg.trainer.weights_only,
                map_location=self.backend.device,
            )
            if not self.cfg.trainer.weights_only:
                self._validate_resume_config(resume_state)
                self.dataloader_step = int(resume_state.get("dataloader_step", resume_state.get("global_step", 0)))
                self.optimizer_step = int(resume_state.get("optimizer_step", 0))
                self.epoch = int(resume_state.get("epoch", 0))
                if hasattr(train_sampler, "load_state_dict"):
                    train_sampler.load_state_dict(resume_state.get("sampler", {}))

        first_batch = next(iter(train_loader))
        if self.freeze_scheduler is not None:
            self.freeze_scheduler.apply(self.global_step)
        run_preflight(
            self.cfg,
            self.model,
            self.output_adapter,
            self.loss_computer,
            first_batch,
            self.backend.device,
            self.logger,
            eval_metric_computer=self.eval_metric_computer,
        )
        if resume_state is not None and not self.cfg.trainer.weights_only:
            self._restore_rng_state(resume_state.get("rng_state", {}))

        start = time.time()
        self.model.train()
        while self.global_step < self.cfg.trainer.max_steps:
            if hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(self.epoch)
            iterator = iter(train_loader)
            exhausted = False
            while self.global_step < self.cfg.trainer.max_steps:
                try:
                    batch = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                self._train_batch(batch, force_sync=(self.global_step + 1 >= self.cfg.trainer.max_steps))
                self._advance_sampler(train_sampler, batch)
                if self.state.rank == 0 and self.global_step % self.cfg.trainer.log_interval == 0:
                    elapsed = max(1e-6, time.time() - start)
                    self.logger.info(
                        "dataloader_step=%d optimizer_step=%d throughput=%.2f samples/s",
                        self.global_step,
                        self.optimizer_step,
                        self._samples_seen() / elapsed,
                    )
                if val_loader and self.global_step > 0 and self.global_step % self.cfg.trainer.val_interval == 0:
                    summary = self.evaluate("val", val_loader)
                    if self.state.rank == 0:
                        metric = self._checkpoint_monitor_value("val", summary)
                        self.checkpoints.save(
                            f"step_{self.global_step:08d}.ckpt",
                            self.model,
                            self.optimizer,
                            self.scheduler,
                            self.scaler,
                            self.ema,
                            self._state_dict(),
                            metric=metric,
                        )
                elif self.state.rank == 0 and self.global_step > 0 and self.global_step % self.cfg.trainer.checkpoint_interval == 0:
                    self.checkpoints.save(
                        f"step_{self.global_step:08d}.ckpt",
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        self.scaler,
                        self.ema,
                        self._state_dict(),
                    )
                if test_loader and self.cfg.trainer.test_interval > 0 and self.global_step > 0 and self.global_step % self.cfg.trainer.test_interval == 0:
                    self.evaluate("test", test_loader)
            if exhausted:
                self.epoch += 1
        if test_loader and self.cfg.trainer.test_at_end:
            self.evaluate("test", test_loader)
        if self.state.rank == 0:
            self.checkpoints.save("final.ckpt", self.model, self.optimizer, self.scheduler, self.scaler, self.ema, self._state_dict())
            self._write_run_summary(start)

    def _train_batch(self, batch: dict[str, Any], force_sync: bool = False) -> None:
        if self.freeze_scheduler is not None:
            self.freeze_scheduler.apply(self.global_step)
        batch = move_to_device(batch, self.backend.device)
        load_error_stats = _batch_load_error_stats(batch)
        load_error_stats, load_error_total = self._global_train_load_error_stats(load_error_stats, batch)
        self._check_train_load_error_ratio(load_error_stats, load_error_total)
        accum = self.cfg.trainer.gradient_accumulation_steps
        sync = force_sync or ((self.global_step + 1) % accum) == 0
        context = self.model.no_sync() if isinstance(self.model, DistributedDataParallel) and not sync else nullcontext()
        with context:
            anomaly_context = torch.autograd.detect_anomaly(check_nan=True) if self.cfg.trainer.detect_anomaly else nullcontext()
            with anomaly_context:
                with self.backend.autocast_context():
                    outputs = self.output_adapter(forward_model(self.model, batch, self.cfg.model))
                    root = {"batch": batch, "outputs": outputs}
                    result = self.loss_computer(root, step=self.global_step)
                    loss = result.total / accum
                if self.cfg.trainer.skip_non_finite and not self._global_loss_is_finite(loss):
                    self.logger.error("non-finite loss at step %d on at least one rank; skipping", self.global_step)
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.state.rank == 0 and self.metrics:
                        self.metrics.write(
                            {
                                "step": self.global_step,
                                "dataloader_step": self.global_step,
                                "optimizer_step": self.optimizer_step,
                                **{f"train/{k}": v for k, v in load_error_stats.items()},
                                "train/non_finite_skip": 1.0,
                            }
                        )
                        self._maybe_save_metric_curves()
                    self.global_step += 1
                    return
                self.scaler.scale(loss).backward()
            if self.freeze_scheduler is not None:
                self.freeze_scheduler.clear_frozen_grads(self.global_step)

        if sync:
            self._apply_gradient_clip()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()
            self.optimizer_step += 1
            if self.ema is not None:
                self.ema.update(self.model)

        if self.state.rank == 0 and self.metrics:
            record = {
                "step": self.global_step,
                "dataloader_step": self.global_step,
                "optimizer_step": self.optimizer_step,
                **{f"train/{k}": v for k, v in load_error_stats.items()},
                **{f"train/{k}": v for k, v in result.values.items()},
            }
            self.metrics.write(record)
            self._maybe_save_metric_curves()
        if self.state.rank == 0 and self.visuals and self.global_step % self.cfg.logging.visual_interval == 0:
            pred = outputs["scale1"]["imgt_pred"]
            self.visuals.submit(
                f"train_step_{self.global_step:08d}",
                {
                    "img0": batch["inputs"]["img0"],
                    "img1": batch["inputs"]["img1"],
                    "target": batch["targets"]["middle"],
                    "pred": pred,
                    "error": (pred - batch["targets"]["middle"]).abs(),
                },
            )
        self.global_step += 1

    @torch.no_grad()
    def evaluate(self, split: str, loader: DataLoader) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        visual_records: list[dict[str, Any]] = []
        was_training = self.model.training
        try:
            with self._eval_weight_context():
                self.model.eval()
                for batch in loader:
                    batch = move_to_device(batch, self.backend.device)
                    outputs = self.output_adapter(forward_model(self.model, batch, self.cfg.model))
                    pred = outputs["scale1"]["imgt_pred"]
                    target = batch["targets"]["middle"]
                    root = {"batch": batch, "outputs": outputs}
                    visual_records.extend(self._collect_eval_visual_samples(split, batch, outputs, pred))
                    psnr_values = psnr(pred, target).detach().cpu().tolist()
                    charb_values = charbonnier(pred, target).detach().cpu().tolist()
                    ssim_values = ssim(pred, target).detach().cpu().tolist()
                    extra_metric_values = {
                        name: values.detach().cpu().tolist()
                        for name, values in self.eval_metric_computer(root).items()
                    }
                    region_mask = self._region_metric_mask(batch)
                    region_psnr_values = None
                    region_charb_values = None
                    region_active = None
                    if region_mask is not None:
                        region_active = (region_mask.flatten(start_dim=1).sum(dim=1) > 0).detach().cpu().tolist()
                        region_psnr_values = masked_psnr(pred, target, region_mask).detach().cpu().tolist()
                        region_charb_values = masked_charbonnier(pred, target, region_mask).detach().cpu().tolist()
                    for i, value in enumerate(psnr_values):
                        sample_load_errors = _sample_load_errors(batch, i)
                        record = {
                            "psnr": float(value),
                            "charbonnier": float(charb_values[i]),
                            "ssim": float(ssim_values[i]),
                            "video_id": batch["meta"]["video_id"][i],
                            "game": batch["meta"]["game"][i],
                            "sample_id": batch["meta"]["sample_id"][i],
                            "load_error_sample": 1.0 if sample_load_errors else 0.0,
                            "load_error_frames": float(len(sample_load_errors)),
                        }
                        for name, values in extra_metric_values.items():
                            record[name] = float(values[i])
                        if region_psnr_values is not None and region_charb_values is not None and region_active and region_active[i]:
                            record["region_psnr"] = float(region_psnr_values[i])
                            record["region_charbonnier"] = float(region_charb_values[i])
                        records.append(record)
        finally:
            self.model.train(was_training)
        self._submit_gathered_eval_visuals(visual_records)
        records = gather_distributed_records(records)
        summary = summarize(records)
        self._check_eval_load_error_ratio(split, summary)
        if self.state.rank == 0 and self.metrics:
            self.metrics.write(
                {
                    "step": self.global_step,
                    "dataloader_step": self.global_step,
                    "optimizer_step": self.optimizer_step,
                    **{f"{split}/{k}": v for k, v in summary.items() if not k.startswith("worst_videos")},
                }
            )
            if "worst_videos" in summary:
                worst_path = self.run_dir / f"{split}_worst_videos_step_{self.global_step:08d}.json"
                worst_path.write_text(json.dumps(summary["worst_videos"], ensure_ascii=False, indent=2), encoding="utf-8")
            if "worst_videos_by_metric" in summary:
                worst_by_metric_path = self.run_dir / f"{split}_worst_videos_by_metric_step_{self.global_step:08d}.json"
                worst_by_metric_path.write_text(json.dumps(summary["worst_videos_by_metric"], ensure_ascii=False, indent=2), encoding="utf-8")
            self._save_metric_curves_latest()
            self.logger.info("%s summary (%s weights): %s", split, self._eval_weight_name(), summary)
        return summary

    def _global_train_load_error_stats(self, stats: dict[str, float], batch: dict[str, Any]) -> tuple[dict[str, float], int]:
        total = _batch_sample_count(batch)
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return stats, total
        values = torch.tensor(
            [
                float(stats.get("load_error_samples", 0.0)),
                float(stats.get("load_error_frames", 0.0)),
                float(total),
            ],
            device=self.backend.device,
            dtype=torch.float64,
        )
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
        return {
            "load_error_samples": float(values[0].item()),
            "load_error_frames": float(values[1].item()),
        }, int(values[2].item())

    def _global_loss_is_finite(self, loss: torch.Tensor) -> bool:
        finite = torch.isfinite(loss.detach())
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return bool(finite.item())
        flag = finite.to(device=self.backend.device, dtype=torch.int64)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        return bool(flag.item())

    def _check_train_load_error_ratio(self, stats: dict[str, float], total: int) -> None:
        threshold = self.cfg.data.max_train_load_error_sample_ratio
        if threshold is None:
            return
        if total <= 0:
            return
        ratio = float(stats.get("load_error_samples", 0.0)) / float(total)
        if ratio > float(threshold):
            raise RuntimeError(
                "train load-error sample ratio exceeded "
                f"data.max_train_load_error_sample_ratio={threshold}: "
                f"{stats.get('load_error_samples', 0.0):.0f}/{total} samples at dataloader_step={self.global_step}"
            )

    def _check_eval_load_error_ratio(self, split: str, summary: dict[str, Any]) -> None:
        threshold = self.cfg.data.max_eval_load_error_sample_ratio
        if threshold is None or not summary:
            return
        ratio = summary.get("load_error_sample_frame")
        if not isinstance(ratio, (int, float)):
            return
        if float(ratio) > float(threshold):
            raise RuntimeError(
                f"{split} load-error sample ratio exceeded "
                f"data.max_eval_load_error_sample_ratio={threshold}: {float(ratio):.6f}"
            )

    def validate(self, loader: DataLoader) -> dict[str, Any]:
        return self.evaluate("val", loader)

    def _collect_eval_visual_samples(
        self,
        split: str,
        batch: dict[str, Any],
        outputs: dict[str, dict[str, torch.Tensor]],
        pred: torch.Tensor,
    ) -> list[dict[str, Any]]:
        if not self.cfg.logging.fixed_val_sample_ids:
            return []
        sample_ids = batch["meta"].get("sample_id", [])
        wanted = set(self.cfg.logging.fixed_val_sample_ids)
        records: list[dict[str, Any]] = []
        for index, sample_id in enumerate(sample_ids):
            if sample_id not in wanted:
                continue
            tensors = {
                "img0": _visual_tensor(batch["inputs"]["img0"][index : index + 1]),
                "img1": _visual_tensor(batch["inputs"]["img1"][index : index + 1]),
                "target": _visual_tensor(batch["targets"]["middle"][index : index + 1]),
                "pred": _visual_tensor(pred[index : index + 1]),
                "error": _visual_tensor((pred[index : index + 1] - batch["targets"]["middle"][index : index + 1]).abs()),
            }
            scale1 = outputs.get("scale1", {})
            if "flowt_0" in scale1:
                tensors["flowt_0"] = _visual_tensor(scale1["flowt_0"][index : index + 1])
            if "flowt_1" in scale1:
                tensors["flowt_1"] = _visual_tensor(scale1["flowt_1"][index : index + 1])
            if "masks" in batch and "region_weight" in batch["masks"]:
                tensors["region_weight"] = _visual_tensor(batch["masks"]["region_weight"][index : index + 1])
            records.append(
                {
                    "name": f"{split}_sample_{sample_id}_step_{self.global_step:08d}",
                    "sample_id": str(sample_id),
                    "rank": self.state.rank,
                    "tensors": tensors,
                }
            )
        return records

    def _submit_gathered_eval_visuals(self, records: list[dict[str, Any]]) -> None:
        if not self.cfg.logging.fixed_val_sample_ids:
            return
        gathered = _gather_eval_visual_records(records)
        if self.state.rank != 0 or self.visuals is None:
            return
        wanted_order = {sample_id: index for index, sample_id in enumerate(self.cfg.logging.fixed_val_sample_ids)}
        gathered.sort(key=lambda item: (wanted_order.get(item.get("sample_id", ""), len(wanted_order)), item.get("rank", 0)))
        for item in gathered:
            self.visuals.submit(str(item["name"]), item["tensors"])

    def _region_metric_mask(self, batch: dict[str, Any]) -> torch.Tensor | None:
        masks = batch.get("masks", {})
        candidates = []
        for key in ("text_mask", "sprite_mask", "motion_union_mask"):
            if key in masks:
                candidates.append(masks[key] > 0.5)
        if "region_weight" in masks:
            candidates.append(masks["region_weight"] > 1.0)
        if not candidates:
            return None
        mask = candidates[0]
        for candidate in candidates[1:]:
            mask = mask | candidate
        if mask.flatten(start_dim=1).sum(dim=1).max() <= 0:
            return None
        return mask.float()

    def _build_loader(self, train: bool, split: str = "val") -> tuple[DataLoader, Any]:
        if train:
            sources = self.cfg.data.train_sources
            aug = self.cfg.data.augmentation
            loader_cfg = self.cfg.data.train_loader
            samples = self.cfg.data.samples_per_epoch
        elif split == "test":
            sources = self.cfg.data.test_sources
            aug = self.cfg.data.val_augmentation
            loader_cfg = self.cfg.data.val_loader
            samples = max(1, sum(1 for _ in sources))
        else:
            sources = self.cfg.data.val_sources
            aug = self.cfg.data.val_augmentation
            loader_cfg = self.cfg.data.val_loader
            samples = max(1, sum(1 for _ in sources))

        if sources:
            dataset = ManifestVfiDataset(sources, augmentation=aug, sample_error_policy=self.cfg.data.sample_error_policy)
            if train:
                sampler = HierarchicalDistributedSampler(
                    dataset,
                    sources,
                    samples_per_epoch=samples,
                    rank=self.state.rank,
                    world_size=self.state.world_size,
                    seed=self.cfg.runtime.seed,
                    replacement=self.cfg.data.sample_with_replacement,
                )
            else:
                sampler = DistributedEvalSampler(
                    dataset_size=len(dataset),
                    rank=self.state.rank,
                    world_size=self.state.world_size,
                )
        else:
            dataset = SyntheticVfiDataset(length=max(samples, 8), augmentation=aug)
            if train:
                sampler = DeterministicIndexSampler(
                    dataset_size=len(dataset),
                    samples_per_epoch=samples,
                    rank=self.state.rank,
                    world_size=self.state.world_size,
                    seed=self.cfg.runtime.seed,
                )
            else:
                sampler = DistributedEvalSampler(
                    dataset_size=len(dataset),
                    rank=self.state.rank,
                    world_size=self.state.world_size,
                )

        kwargs: dict[str, Any] = {
            "batch_size": loader_cfg.batch_size_per_device,
            "sampler": sampler,
            "num_workers": loader_cfg.num_workers,
            "pin_memory": loader_cfg.pin_memory and self.backend.name == "cuda",
            "collate_fn": collate_batch,
            "persistent_workers": loader_cfg.persistent_workers if loader_cfg.num_workers > 0 else False,
        }
        if loader_cfg.num_workers > 0:
            kwargs["prefetch_factor"] = loader_cfg.prefetch_factor
        return DataLoader(dataset, **kwargs), sampler

    def _log_training_setup(self, train_loader: DataLoader, val_loader: DataLoader | None, test_loader: DataLoader | None) -> None:
        if self.state.rank != 0:
            return
        dataloader_global_batch = self.cfg.data.train_loader.batch_size_per_device * self.state.world_size
        optimizer_global_batch = dataloader_global_batch * self.cfg.trainer.gradient_accumulation_steps
        self.logger.info(
            "training setup: world_size=%d per_device_batch=%d dataloader_global_batch=%d "
            "gradient_accumulation_steps=%d optimizer_global_batch=%d train_dataset=%d "
            "samples_per_epoch=%d train_workers_per_rank=%d val_enabled=%s test_enabled=%s",
            self.state.world_size,
            self.cfg.data.train_loader.batch_size_per_device,
            dataloader_global_batch,
            self.cfg.trainer.gradient_accumulation_steps,
            optimizer_global_batch,
            len(train_loader.dataset),
            self.cfg.data.samples_per_epoch,
            self.cfg.data.train_loader.num_workers,
            val_loader is not None,
            test_loader is not None,
        )

    def _validate_data_splits(self) -> None:
        if not (self.cfg.data.train_sources or self.cfg.data.val_sources or self.cfg.data.test_sources):
            return
        validate_video_split_overlap(
            self.cfg.data.train_sources,
            self.cfg.data.val_sources,
            self.cfg.data.test_sources,
            policy=self.cfg.data.split_overlap_policy,
            logger=self.logger,
        )

    def _state_dict(self) -> dict[str, Any]:
        return {
            "global_step": self.global_step,
            "dataloader_step": self.global_step,
            "optimizer_step": self.optimizer_step,
            "epoch": self.epoch,
            "sampler": self.train_sampler.state_dict() if hasattr(self.train_sampler, "state_dict") else {},
            "rng_state": self._capture_rng_state(),
            "config": self.cfg.to_dict(),
            "runtime": {
                "backend": self.backend.name,
                "rank": self.state.rank,
                "world_size": self.state.world_size,
            },
        }

    def _write_run_summary(self, start_time: float) -> None:
        elapsed = max(1e-6, time.time() - start_time)
        samples = self._samples_seen()
        write_run_summary(
            self.run_dir,
            {
                "dataloader_step": self.global_step,
                "optimizer_step": self.optimizer_step,
                "epoch": self.epoch,
                "elapsed_seconds": elapsed,
                "samples": samples,
                "samples_per_second": samples / elapsed,
                "world_size": self.state.world_size,
                "per_device_batch": self.cfg.data.train_loader.batch_size_per_device,
                "dataloader_global_batch": self.cfg.data.train_loader.batch_size_per_device * self.state.world_size,
                "optimizer_global_batch": self.cfg.data.train_loader.batch_size_per_device * self.state.world_size * self.cfg.trainer.gradient_accumulation_steps,
                "gradient_accumulation_steps": self.cfg.trainer.gradient_accumulation_steps,
                "source_weight_semantics": "target sampling shares",
                "train_sampling_replacement": self.cfg.data.sample_with_replacement,
            },
        )
        if self.metrics is not None:
            self.metrics.save_curves(self.run_dir / "artifacts" / "metrics_curves.png")

    def _samples_seen(self) -> int:
        return self.global_step * self.cfg.data.train_loader.batch_size_per_device * self.state.world_size

    def _maybe_save_metric_curves(self) -> None:
        if self.metrics is None:
            return
        interval = int(self.cfg.logging.curve_interval)
        if interval <= 0:
            return
        if self.global_step <= 0 or self.global_step % interval != 0:
            return
        self._save_metric_curves_latest()

    def _save_metric_curves_latest(self) -> None:
        if self.metrics is not None:
            self.metrics.save_curves(self.run_dir / "artifacts" / "metrics_curves_latest.png")

    def _eval_weight_context(self) -> Any:
        if self.ema is not None and self.cfg.trainer.ema.get("use_for_eval", False):
            return self.ema.apply_to(self.model)
        return nullcontext()

    def _eval_weight_name(self) -> str:
        return "ema" if self.ema is not None and self.cfg.trainer.ema.get("use_for_eval", False) else "model"

    def _checkpoint_monitor_value(self, split: str, summary: dict[str, Any]) -> float | None:
        monitor = self.cfg.checkpoint.monitor
        candidates = [monitor]
        split_prefix = f"{split}/"
        if monitor.startswith(split_prefix):
            candidates.append(monitor[len(split_prefix) :])
        elif "/" not in monitor:
            candidates.append(monitor)
        for key in candidates:
            value = summary.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        self.logger.warning(
            "checkpoint monitor %r was not found as a numeric value in %s summary; best checkpoint will not update",
            monitor,
            split,
        )
        return None

    def _apply_gradient_clip(self) -> None:
        clip_cfg = self.cfg.trainer.gradient_clip or {}
        clip_type = str(clip_cfg.get("type", "norm")).lower()
        value = float(clip_cfg.get("value", 0.0))
        if clip_type == "none" or value <= 0:
            return
        self.scaler.unscale_(self.optimizer)
        if clip_type == "norm":
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), value)
            return
        if clip_type == "value":
            torch.nn.utils.clip_grad_value_(self.model.parameters(), value)
            return
        raise ValueError("trainer.gradient_clip.type must be one of: norm, value, none")

    def _advance_sampler(self, sampler: Any, batch: dict[str, Any]) -> None:
        if hasattr(sampler, "advance"):
            sampler.advance(int(batch["inputs"]["img0"].shape[0]))

    def _validate_resume_config(self, state: dict[str, Any]) -> None:
        saved_config = state.get("config")
        if not saved_config:
            self.logger.warning("checkpoint has no config snapshot; skipping resume config validation")
            return
        diffs = diff_configs(saved_config, self.cfg.to_dict())
        if diffs:
            preview = "\n".join(diffs[:20])
            raise ValueError(f"checkpoint config differs from current config:\n{preview}")

    def _capture_rng_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        try:
            import numpy as np

            state["numpy"] = np.random.get_state()
        except Exception as exc:
            self.logger.warning("numpy RNG state could not be captured; exact resume may not include numpy RNG: %s", exc)
        return state

    def _restore_rng_state(self, state: dict[str, Any]) -> None:
        if not state:
            self.logger.warning("checkpoint has no RNG state; exact resume is not guaranteed")
            return
        if "python" in state:
            random.setstate(state["python"])
        if "torch" in state:
            torch.set_rng_state(state["torch"].cpu())
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
        if "numpy" in state:
            try:
                import numpy as np

                np.random.set_state(state["numpy"])
            except Exception as exc:
                self.logger.warning("numpy RNG state could not be restored; exact resume is not guaranteed: %s", exc)


def _runtime_state(cfg: Config) -> RuntimeState:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return RuntimeState(rank=rank, world_size=world, local_rank=local_rank, distributed=cfg.runtime.ddp or world > 1)


def _validate_distributed_env(state: RuntimeState) -> None:
    if not state.distributed:
        return
    required = ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE")
    missing = [name for name in required if os.environ.get(name) is None]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"distributed training requires environment variables {joined}; "
            "launch with torchrun or set MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE, and LOCAL_RANK"
        )
    if state.world_size <= 1:
        raise ValueError("distributed training requires WORLD_SIZE > 1; disable runtime.ddp for single-process runs")


def _resolve_freeze_strategy(strategy: str, distributed: bool) -> str:
    if strategy == "auto":
        return "grad_mask" if distributed else "requires_grad"
    if strategy not in {"requires_grad", "grad_mask"}:
        raise ValueError("trainer.freeze_strategy must be one of: auto, requires_grad, grad_mask")
    return strategy


def _visual_tensor(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu()


def _sample_load_errors(batch: dict[str, Any], index: int) -> list[Any]:
    meta = batch.get("meta", {})
    load_errors = meta.get("load_errors")
    if isinstance(load_errors, list) and index < len(load_errors):
        errors = load_errors[index]
        if isinstance(errors, list):
            return errors
        if errors:
            return [errors]
    had_errors = meta.get("had_load_error")
    if isinstance(had_errors, list) and index < len(had_errors) and had_errors[index]:
        return [{"error": "load error metadata present without details"}]
    return []


def _batch_load_error_stats(batch: dict[str, Any]) -> dict[str, float]:
    meta = batch.get("meta", {})
    sample_ids = meta.get("sample_id", [])
    if not isinstance(sample_ids, list):
        sample_ids = []
    error_samples = 0
    error_frames = 0
    for index in range(len(sample_ids)):
        errors = _sample_load_errors(batch, index)
        if errors:
            error_samples += 1
            error_frames += len(errors)
    return {
        "load_error_samples": float(error_samples),
        "load_error_frames": float(error_frames),
    }


def _batch_sample_count(batch: dict[str, Any]) -> int:
    sample_ids = batch.get("meta", {}).get("sample_id", [])
    if isinstance(sample_ids, list):
        return len(sample_ids)
    return 0


def _gather_eval_visual_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return records
    world_size = torch.distributed.get_world_size()
    gathered: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
    torch.distributed.all_gather_object(gathered, records)
    flat: list[dict[str, Any]] = []
    for rank_records in gathered:
        flat.extend(rank_records)
    return flat
