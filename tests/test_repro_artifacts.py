import json

from PIL import Image

from vfipipeline.config import load_config
from vfipipeline.config.schema import SourceConfig
from vfipipeline.data.manifest import build_manifest
from vfipipeline.engine.artifacts import write_startup_artifacts
from vfipipeline.engine.trainer import Trainer


def _write_frame(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(path)


def test_write_startup_artifacts_records_environment_and_workers(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    write_startup_artifacts(tmp_path, cfg, mode="train", config_path="configs/smoke.yaml", overrides=["trainer.max_steps=1"])

    artifacts = tmp_path / "artifacts"
    run_info = json.loads((artifacts / "run_info.json").read_text(encoding="utf-8"))
    assert run_info["mode"] == "train"
    assert run_info["config_path"] == "configs/smoke.yaml"
    assert run_info["worker_settings"]["dataloader_global_batch"] == 2
    assert run_info["worker_settings"]["optimizer_global_batch"] == 2
    assert run_info["worker_settings"]["derived_global_batch"] == 2
    assert run_info["worker_settings"]["source_weight_semantics"] == "target sampling shares"
    assert run_info["worker_settings"]["train_sampling_replacement"] is True
    assert "trainer.max_steps" in run_info["step_semantics"]["dataloader_step"]
    assert "gradient_accumulation_steps" in run_info["step_semantics"]["optimizer_step"]
    assert "alias" in run_info["step_semantics"]["global_step"]
    assert (artifacts / "dependencies.json").exists()
    assert (artifacts / "git.json").exists()
    assert (artifacts / "git_diff.patch").exists()

    manifest_summary = json.loads((artifacts / "manifest_summary.json").read_text(encoding="utf-8"))
    assert manifest_summary == {"test": [], "train": [], "val": []}


def test_write_startup_artifacts_manifest_summary_filters_configured_source(tmp_path):
    chosen_scene = tmp_path / "data" / "GameA" / "chosen"
    ignored_scene = tmp_path / "data" / "GameA" / "ignored"
    for frame in range(4):
        _write_frame(chosen_scene / f"video0_{frame:05d}.png")
        _write_frame(ignored_scene / f"video0_{frame:05d}.png")
    manifest_path = tmp_path / "mixed.json"
    build_manifest(
        [
            {"name": "chosen", "glob": str(chosen_scene)},
            {"name": "ignored", "glob": str(ignored_scene)},
        ],
        manifest_path,
    )

    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_sources = [SourceConfig(name="chosen", manifest=str(manifest_path), weight=1.0)]
    write_startup_artifacts(tmp_path, cfg, mode="train", config_path="configs/smoke.yaml", overrides=[])

    manifest_summary = json.loads((tmp_path / "artifacts" / "manifest_summary.json").read_text(encoding="utf-8"))
    train_summary = manifest_summary["train"][0]
    assert train_summary["configured_source"] == "chosen"
    assert train_summary["clip_count"] == 2
    assert train_summary["manifest_clip_count"] == 4
    assert train_summary["manifest_sources"] == ["chosen", "ignored"]
    assert [item["source"] for item in train_summary["sources"]] == ["chosen"]


def test_trainer_writes_run_summary_artifact(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.max_steps = 2
    cfg.trainer.log_interval = 1000
    cfg.trainer.checkpoint_interval = 1000
    cfg.logging.visual_interval = 1000

    trainer = Trainer(cfg, tmp_path / "run")
    try:
        trainer.fit()
    finally:
        trainer.close()

    summary = json.loads((tmp_path / "run" / "artifacts" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["dataloader_step"] == 2
    assert summary["optimizer_step"] == 2
    assert summary["samples"] == 4
    assert summary["samples_per_second"] > 0
    assert summary["dataloader_global_batch"] == 2
    assert summary["optimizer_global_batch"] == 2
    assert summary["source_weight_semantics"] == "target sampling shares"
    assert summary["train_sampling_replacement"] is True
    assert "trainer.max_steps" in summary["step_semantics"]["dataloader_step"]
    assert "gradient_accumulation_steps" in summary["step_semantics"]["optimizer_step"]
    log_text = (tmp_path / "run" / "rank0.log").read_text(encoding="utf-8")
    assert "training setup:" in log_text
    assert "optimizer_global_batch=2" in log_text
