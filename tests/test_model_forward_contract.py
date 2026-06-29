import logging

import torch
from PIL import Image

from vfipipeline.config import load_config
from vfipipeline.config.schema import LossConfig, SourceConfig
from vfipipeline.data.dataset import collate_batch
from vfipipeline.data.manifest import build_manifest
from vfipipeline.engine.preflight import run_preflight
from vfipipeline.engine.trainer import Trainer
from vfipipeline.losses import LossComputer
from vfipipeline.models import build_model, build_output_adapter


def _multi_frame_item(sample_index: int, frame_count: int) -> dict:
    height = width = 16
    gen = torch.Generator().manual_seed(1000 + sample_index)
    frames = [torch.rand(3, height, width, generator=gen) for _ in range(frame_count)]
    return {
        "frames": frames,
        "img0": frames[0],
        "img1": frames[-1],
        "targets": {"middle": frames[frame_count // 2]},
        "masks": {
            "text_mask": torch.zeros(1, height, width),
            "sprite_mask": torch.zeros(1, height, width),
            "motion_union_mask": torch.zeros(1, height, width),
            "region_weight": torch.ones(1, height, width),
        },
        "meta": {
            "sample_id": f"multi-{frame_count}-{sample_index}",
            "source": "synthetic",
            "game": "synthetic",
            "scene": "synthetic",
            "video_id": "synthetic/video0",
            "frame_ids": list(range(frame_count)),
            "paths": [],
        },
    }


def _preflight_with_batch(cfg, batch) -> dict:
    model = build_model(cfg.model)
    adapter = build_output_adapter(cfg.model.output_adapter)
    loss_computer = LossComputer(cfg.losses)
    return run_preflight(
        cfg,
        model,
        adapter,
        loss_computer,
        batch,
        torch.device("cpu"),
        logging.getLogger("tests.model_forward_contract"),
    )


def _write_frame(path, frame: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    color = (20 + frame * 20, 40 + frame * 15, 80 + frame * 10)
    Image.new("RGB", (16, 16), color=color).save(path)


def _build_multiframe_manifest(tmp_path, name: str, frame_count: int, clip_offsets: tuple[int, ...]):
    scene = tmp_path / "data" / "GameMF" / name
    for frame in range(frame_count):
        _write_frame(scene / f"clip_{frame:05d}.png", frame)
    manifest = tmp_path / f"{name}.json"
    build_manifest([{"name": name, "glob": str(scene)}], manifest, clip_offsets=clip_offsets)
    return manifest


def _prepare_manifest_training_config(config_path: str, manifest, source_name: str):
    cfg = load_config(config_path)
    cfg.runtime.device = "cpu"
    cfg.runtime.amp_dtype = "fp32"
    cfg.data.train_sources = [SourceConfig(name=source_name, manifest=str(manifest), weight=1.0)]
    cfg.data.val_sources = []
    cfg.data.test_sources = []
    cfg.data.samples_per_epoch = 2
    cfg.data.train_loader.batch_size_per_device = 2
    cfg.data.train_loader.num_workers = 0
    cfg.data.train_loader.persistent_workers = False
    cfg.data.train_loader.pin_memory = False
    cfg.data.val_loader.num_workers = 0
    cfg.data.val_loader.persistent_workers = False
    cfg.data.augmentation.enabled = False
    cfg.data.val_augmentation.enabled = False
    cfg.trainer.max_steps = 1
    cfg.trainer.log_interval = 100
    cfg.trainer.val_interval = 100
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.trainer.checkpoint_interval = 100
    cfg.trainer.ema["enabled"] = False
    cfg.logging.visual_interval = 100
    return cfg


def test_trainer_supports_batch_forward_mode(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.model.target = "vfipipeline.models.dummy:BatchDictVFIModel"
    cfg.model.forward_mode = "batch"
    cfg.trainer.max_steps = 1
    cfg.trainer.val_interval = 100
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100

    trainer = Trainer(cfg, tmp_path / "batch_forward")
    try:
        trainer.fit()
    finally:
        trainer.close()

    assert (tmp_path / "batch_forward" / "checkpoints" / "final.ckpt").exists()


def test_preflight_supports_one_to_many_batch_contract():
    cfg = load_config("configs/smoke.yaml")
    cfg.model.target = "vfipipeline.models.dummy:OneToManyDummyVFIModel"
    cfg.model.forward_mode = "batch"
    cfg.model.output_adapter = "vfipipeline.models.adapters:StrictDictOutputAdapter"
    cfg.losses = [
        LossConfig(
            name="first_middle",
            type="charbonnier",
            pred="outputs.scale1.img1_pred",
            target="batch.targets.frames.f1",
        ),
        LossConfig(
            name="second_middle",
            type="charbonnier",
            pred="outputs.scale1.img2_pred",
            target="batch.targets.frames.f2",
        ),
    ]

    batch = collate_batch([_multi_frame_item(0, 4), _multi_frame_item(1, 4)])
    report = _preflight_with_batch(cfg, batch)

    assert "losses.first_middle.pred" in report["selector_checks"]
    assert "losses.second_middle.target" in report["selector_checks"]


def test_preflight_supports_sliding_window_batch_contract():
    cfg = load_config("configs/smoke.yaml")
    cfg.model.target = "vfipipeline.models.dummy:SlidingWindowDummyVFIModel"
    cfg.model.forward_mode = "batch"
    cfg.model.output_adapter = "vfipipeline.models.adapters:StrictDictOutputAdapter"
    cfg.losses = [
        LossConfig(
            name="window0",
            type="charbonnier",
            pred="outputs.window0.imgt_pred",
            target="batch.targets.frames.f1",
        ),
        LossConfig(
            name="window1",
            type="charbonnier",
            pred="outputs.window1.imgt_pred",
            target="batch.targets.frames.f2",
        ),
        LossConfig(
            name="window2",
            type="charbonnier",
            pred="outputs.window2.imgt_pred",
            target="batch.targets.frames.f3",
        ),
    ]

    batch = collate_batch([_multi_frame_item(0, 5), _multi_frame_item(1, 5)])
    report = _preflight_with_batch(cfg, batch)

    assert "outputs.window0.imgt_pred" in report["outputs"]
    assert "losses.window2.target" in report["selector_checks"]


def test_one_to_many_example_trains_with_manifest_clip_offsets(tmp_path):
    manifest = _build_multiframe_manifest(tmp_path, "one_to_many", frame_count=6, clip_offsets=(0, 1, 2, 3))
    cfg = _prepare_manifest_training_config("configs/examples/one_to_many.yaml", manifest, "one_to_many")

    trainer = Trainer(cfg, tmp_path / "one_to_many_manifest")
    try:
        trainer.fit()
    finally:
        trainer.close()

    assert trainer.global_step == 1
    assert (tmp_path / "one_to_many_manifest" / "checkpoints" / "final.ckpt").exists()


def test_sliding_window_example_trains_with_manifest_clip_offsets(tmp_path):
    manifest = _build_multiframe_manifest(tmp_path, "sliding_window", frame_count=7, clip_offsets=(0, 1, 2, 3, 4))
    cfg = _prepare_manifest_training_config("configs/examples/sliding_window.yaml", manifest, "sliding_window")

    trainer = Trainer(cfg, tmp_path / "sliding_window_manifest")
    try:
        trainer.fit()
    finally:
        trainer.close()

    assert trainer.global_step == 1
    assert (tmp_path / "sliding_window_manifest" / "checkpoints" / "final.ckpt").exists()
