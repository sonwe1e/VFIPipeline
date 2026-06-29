from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DummyVFIModel(nn.Module):
    """Tiny model for smoke tests and preflight validation."""

    def __init__(self, channels: int = 3, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 3, padding=1),
            nn.Sigmoid(),
        )
        self.flow = nn.Conv2d(channels * 2, 4, 3, padding=1)

    def forward(self, img0: torch.Tensor, img1: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        x = torch.cat([img0, img1], dim=1)
        pred = self.net(x)
        flow = self.flow(x)
        half = F.interpolate(pred, scale_factor=0.5, mode="bilinear", align_corners=False)
        return {
            "scale1": {
                "imgt_pred": pred,
                "warped_img0": img0,
                "warped_img1": img1,
                "warped_img": (img0 + img1) * 0.5,
                "flowt_0": flow[:, :2],
                "flowt_1": flow[:, 2:],
                "mask0": torch.ones_like(pred[:, :1]),
                "mask1": torch.ones_like(pred[:, :1]),
            },
            "scale2": {
                "imgt_pred": half,
                "flowt_0": F.interpolate(flow[:, :2], scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5,
                "flowt_1": F.interpolate(flow[:, 2:], scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5,
            },
        }


class BatchDictVFIModel(DummyVFIModel):
    """Smoke model that consumes the full collated batch contract."""

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
        frames = batch.get("frames")
        if frames is not None and len(frames) >= 3:
            return super().forward(frames[0], frames[2])
        return super().forward(batch["inputs"]["img0"], batch["inputs"]["img1"])


class OneToManyDummyVFIModel(DummyVFIModel):
    """Example contract for endpoint-to-multiple-intermediate supervision."""

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
        frames = batch.get("frames")
        if frames is None or len(frames) < 4:
            return super().forward(batch["inputs"]["img0"], batch["inputs"]["img1"])

        outputs = super().forward(frames[0], frames[-1])
        pred = outputs["scale1"]["imgt_pred"]
        first = torch.lerp(frames[0], frames[-1], 1.0 / 3.0)
        second = torch.lerp(frames[0], frames[-1], 2.0 / 3.0)
        outputs["scale1"]["img1_pred"] = torch.clamp(pred * 0.5 + first * 0.5, 0.0, 1.0)
        outputs["scale1"]["img2_pred"] = torch.clamp(pred * 0.5 + second * 0.5, 0.0, 1.0)
        return outputs


class SlidingWindowDummyVFIModel(DummyVFIModel):
    """Example contract for overlapping three-frame windows inside a longer clip."""

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
        frames = batch.get("frames")
        if frames is None or len(frames) < 5:
            outputs = super().forward(batch["inputs"]["img0"], batch["inputs"]["img1"])
            outputs["window0"] = {"imgt_pred": outputs["scale1"]["imgt_pred"]}
            return outputs

        window_outputs = [super().forward(frames[start], frames[start + 2]) for start in range(3)]
        outputs: dict[str, dict[str, torch.Tensor]] = {
            f"window{start}": {"imgt_pred": item["scale1"]["imgt_pred"]}
            for start, item in enumerate(window_outputs)
        }
        outputs["scale1"] = dict(window_outputs[1]["scale1"])
        outputs["scale2"] = dict(window_outputs[1]["scale2"])
        return outputs
