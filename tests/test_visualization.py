import time
import json

import torch
from PIL import Image

from vfipipeline.visualization import AsyncImageWriter


def test_async_visual_writer_submit_is_bounded(tmp_path):
    writer = AsyncImageWriter(tmp_path / "visuals", max_queue=1)
    tensors = {
        "img0": torch.rand(1, 3, 16, 16),
        "pred": torch.rand(1, 3, 16, 16),
        "error": torch.rand(1, 1, 16, 16),
    }
    start = time.perf_counter()
    try:
        for index in range(32):
            writer.submit(f"sample_{index:03d}", tensors)
    finally:
        writer.close()
    assert time.perf_counter() - start < 5.0


def test_visual_writer_saves_raw_images_and_flow_metadata(tmp_path):
    writer = AsyncImageWriter(tmp_path / "visuals", max_queue=4, flow_max_magnitude=0.5)
    try:
        writer.submit(
            "eval/sample:001",
            {
                "pred": torch.rand(1, 3, 8, 8),
                "flowt_0": torch.randn(1, 2, 8, 8),
            },
        )
    finally:
        writer.close()

    assert (tmp_path / "visuals" / "eval_sample_001.png").exists()
    assert (tmp_path / "visuals" / "raw" / "eval_sample_001" / "pred.png").exists()
    flow_path = tmp_path / "visuals" / "raw" / "eval_sample_001" / "flowt_0.png"
    assert flow_path.exists()
    assert Image.open(flow_path).mode == "RGB"
    lines = (tmp_path / "visuals" / "flow_ranges.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["max_magnitude"] == 0.5
