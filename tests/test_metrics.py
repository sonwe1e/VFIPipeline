import logging
from pathlib import Path

import torch

from vfipipeline.engine.metrics import flatten_record_batches, gather_distributed_records, summarize
from vfipipeline.utils.logging import JsonlWriter, log_table

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_flatten_record_batches_preserves_rank_order():
    records = flatten_record_batches([[{"rank": 0, "id": "a"}], [], [{"rank": 2, "id": "b"}]])
    assert records == [{"rank": 0, "id": "a"}, {"rank": 2, "id": "b"}]


def test_gather_distributed_records_uses_all_gather_object(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def fake_all_gather_object(output, local_records):
        output[0] = [{"rank": 0, "sample_id": "a"}]
        output[1] = local_records

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather_object)

    gathered = gather_distributed_records([{"rank": 1, "sample_id": "b"}])
    assert gathered == [{"rank": 0, "sample_id": "a"}, {"rank": 1, "sample_id": "b"}]


def test_summarize_includes_generic_numeric_metrics():
    summary = summarize(
        [
            {"psnr": 20.0, "charbonnier": 0.1, "ssim": 0.9, "video_id": "v1", "game": "g1"},
            {"psnr": 10.0, "charbonnier": 0.3, "ssim": 0.7, "video_id": "v2", "game": "g1"},
        ]
    )
    assert summary["psnr_frame"] == 15.0
    assert summary["record_count"] == 2
    assert summary["video_count"] == 2
    assert summary["game_count"] == 1
    assert summary["charbonnier_frame"] == 0.2
    assert summary["ssim_frame"] == 0.8
    assert summary["psnr_video"] == 15.0
    assert summary["charbonnier_video"] == 0.2
    assert summary["ssim_game_macro"] == 0.8
    assert summary["worst_videos"][0][0] == "v2"
    assert summary["worst_videos_by_metric"]["psnr"][0][0] == "v2"
    assert summary["worst_videos_by_metric"]["charbonnier"][0][0] == "v2"


def test_summarize_keeps_load_error_stats_out_of_worst_video_rankings():
    summary = summarize(
        [
            {"psnr": 20.0, "load_error_sample": 0.0, "load_error_frames": 0.0, "video_id": "v1", "game": "g1"},
            {"psnr": 10.0, "load_error_sample": 1.0, "load_error_frames": 2.0, "video_id": "v2", "game": "g1"},
        ]
    )
    assert summary["load_error_sample_frame"] == 0.5
    assert summary["load_error_frames_frame"] == 1.0
    assert "load_error_sample" not in summary["worst_videos_by_metric"]
    assert "load_error_frames" not in summary["worst_videos_by_metric"]
    assert summary["worst_videos_by_metric"]["psnr"][0][0] == "v2"


def test_jsonl_writer_appends_csv_and_generates_curves(tmp_path):
    writer = JsonlWriter(tmp_path / "metrics.jsonl")
    writer.write({"step": 1, "dataloader_step": 1, "optimizer_step": 1, "train/loss": 0.5})
    writer.write({"step": 2, "dataloader_step": 2, "optimizer_step": 2, "train/loss": 0.25})
    writer.save_curves(tmp_path / "curves.png")

    csv_text = (tmp_path / "metrics.csv").read_text(encoding="utf-8")
    assert "train/loss" in csv_text
    assert (tmp_path / "curves.png").exists()


def test_log_table_uses_logger_without_direct_console_output(capsys):
    logger = logging.getLogger("tests.log_table_no_console")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False

    log_table(logger, "sources", [{"source": "train", "clips": 3}])

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_vfipipeline_runtime_code_does_not_use_print_calls():
    offenders = []
    for path in sorted((REPO_ROOT / "vfipipeline").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "print(" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []
