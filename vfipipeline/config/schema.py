from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Literal, Optional


@dataclass
class RuntimeConfig:
    device: str = "auto"
    amp_dtype: Literal["fp32", "fp16", "bf16"] = "fp32"
    seed: int = 42
    ddp: bool = False
    find_unused_parameters: bool = True
    static_graph: bool = False


@dataclass
class DataLoaderConfig:
    batch_size_per_device: int = 2
    num_workers: int = 2
    prefetch_factor: int = 2
    persistent_workers: bool = False
    pin_memory: bool = True


@dataclass
class SourceConfig:
    name: str
    manifest: str
    weight: float = 1.0


@dataclass
class AugmentationConfig:
    enabled: bool = True
    resize: Optional[list[int]] = None
    crop_size: Optional[list[int]] = None
    crop_mode: Literal["random", "center"] = "random"
    horizontal_flip_prob: float = 0.5
    temporal_reverse_prob: float = 0.5
    color_mode: Literal["consistent", "per_frame", "none"] = "consistent"
    color_jitter_strength: float = 0.0
    affine: dict[str, Any] = field(default_factory=dict)
    overlay: dict[str, Any] = field(default_factory=dict)
    focus_crop: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataConfig:
    train_sources: list[SourceConfig] = field(default_factory=list)
    val_sources: list[SourceConfig] = field(default_factory=list)
    test_sources: list[SourceConfig] = field(default_factory=list)
    split_overlap_policy: Literal["error", "warn", "ignore"] = "error"
    sample_error_policy: Literal["error", "placeholder"] = "error"
    max_train_load_error_sample_ratio: Optional[float] = None
    max_eval_load_error_sample_ratio: Optional[float] = None
    train_loader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    val_loader: DataLoaderConfig = field(default_factory=lambda: DataLoaderConfig(batch_size_per_device=1, num_workers=1))
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    val_augmentation: AugmentationConfig = field(default_factory=lambda: AugmentationConfig(enabled=False, crop_mode="center", temporal_reverse_prob=0.0, horizontal_flip_prob=0.0, color_mode="none"))
    samples_per_epoch: int = 1024
    sample_with_replacement: bool = True


@dataclass
class ModelConfig:
    target: str = "vfipipeline.models.dummy:DummyVFIModel"
    args: dict[str, Any] = field(default_factory=dict)
    output_adapter: str = "vfipipeline.models.adapters:DefaultOutputAdapter"
    forward_mode: Literal["selectors", "batch"] = "selectors"
    forward_inputs: list[str] = field(default_factory=lambda: ["batch.inputs.img0", "batch.inputs.img1"])
    forward_kwargs: dict[str, str] = field(default_factory=dict)


@dataclass
class LossConfig:
    name: str
    type: str
    pred: str
    target: Optional[str] = None
    weight: float = 1.0
    interval: int = 1
    mask: Optional[str] = None
    ohem: Optional[dict[str, Any]] = None
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalMetricConfig:
    name: str
    type: str
    pred: str = "outputs.scale1.imgt_pred"
    target: str = "batch.targets.middle"
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizerConfig:
    type: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    param_groups: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SchedulerConfig:
    type: str = "none"
    warmup_steps: int = 0
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainerConfig:
    max_steps: int = 100
    gradient_accumulation_steps: int = 1
    gradient_clip: dict[str, Any] = field(default_factory=lambda: {"type": "norm", "value": 1.0})
    detect_anomaly: bool = False
    skip_non_finite: bool = True
    log_interval: int = 10
    val_interval: int = 100
    test_interval: int = 0
    test_at_end: bool = True
    checkpoint_interval: int = 100
    resume: Optional[str] = None
    weights_only: bool = False
    freeze_strategy: Literal["auto", "requires_grad", "grad_mask"] = "auto"
    freeze_schedules: list[dict[str, Any]] = field(default_factory=list)
    ema: dict[str, Any] = field(default_factory=lambda: {"enabled": True, "decay": 0.999})


@dataclass
class LoggingConfig:
    run_root: str = "runs"
    run_name: str = "debug"
    async_visual_queue: int = 8
    visual_interval: int = 100
    curve_interval: int = 0
    fixed_val_sample_ids: list[str] = field(default_factory=list)
    flow_visual_max_magnitude: Optional[float] = None


@dataclass
class CheckpointConfig:
    keep_last: int = 3
    monitor: str = "val/psnr_frame"
    mode: Literal["min", "max"] = "max"


@dataclass
class Config:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    losses: list[LossConfig] = field(default_factory=list)
    eval_metrics: list[EvalMetricConfig] = field(default_factory=list)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def path_from(value: str | Path) -> Path:
    return value if isinstance(value, Path) else Path(value)
