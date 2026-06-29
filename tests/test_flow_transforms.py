import random

import torch

from vfipipeline.config.schema import AugmentationConfig
from vfipipeline.data.transforms import apply_clip_transforms


def test_flow_resize_and_flip_vector_components():
    random.seed(1)
    frames = [torch.zeros(3, 8, 8), torch.zeros(3, 8, 8), torch.zeros(3, 8, 8)]
    flow = torch.ones(2, 8, 8)
    cfg = AugmentationConfig(
        enabled=True,
        resize=[16, 4],
        crop_size=None,
        horizontal_flip_prob=1.0,
        temporal_reverse_prob=0.0,
        color_mode="none",
    )
    batch = {"frames": frames, "masks": {}, "flows": {"flow_gt": flow}, "meta": {}}
    out = apply_clip_transforms(batch, cfg)
    flow_out = out["flow_gt"]
    assert flow_out.shape[-2:] == (16, 4)
    assert torch.allclose(flow_out[0], torch.full((16, 4), -0.5))
    assert torch.allclose(flow_out[1], torch.full((16, 4), 2.0))


def test_temporal_reverse_swaps_directional_flow_keys_and_negates():
    random.seed(2)
    frames = [torch.full((3, 4, 4), value) for value in (0.0, 0.5, 1.0)]
    flowt_0 = torch.full((2, 4, 4), 2.0)
    flowt_1 = torch.full((2, 4, 4), 5.0)
    flow0_1 = torch.full((2, 4, 4), 7.0)
    flow1_0 = torch.full((2, 4, 4), 11.0)
    flow_gt = torch.full((2, 4, 4), 13.0)
    cfg = AugmentationConfig(
        enabled=True,
        resize=None,
        crop_size=None,
        horizontal_flip_prob=0.0,
        temporal_reverse_prob=1.0,
        color_mode="none",
    )
    batch = {
        "frames": frames,
        "masks": {},
        "flows": {
            "flowt_0": flowt_0,
            "flowt_1": flowt_1,
            "flow0_1": flow0_1,
            "flow1_0": flow1_0,
            "flow_gt": flow_gt,
        },
        "meta": {},
    }

    out = apply_clip_transforms(batch, cfg)

    assert torch.equal(out["inputs"]["img0"], frames[2])
    assert torch.equal(out["inputs"]["img1"], frames[0])
    assert torch.equal(out["flows"]["flowt_0"], -flowt_1)
    assert torch.equal(out["flows"]["flowt_1"], -flowt_0)
    assert torch.equal(out["flows"]["flow0_1"], -flow1_0)
    assert torch.equal(out["flows"]["flow1_0"], -flow0_1)
    assert torch.equal(out["flows"]["flow_gt"], -flow_gt)
    assert out["meta"]["transform_state"]["temporal_flow_key_map"] == {
        "flowt_0": "flowt_1",
        "flowt_1": "flowt_0",
        "flow0_1": "flow1_0",
        "flow1_0": "flow0_1",
        "flow_gt": "flow_gt",
    }


def test_affine_rotation_updates_flow_vector_components():
    random.seed(3)
    frames = [torch.zeros(3, 5, 5), torch.zeros(3, 5, 5), torch.zeros(3, 5, 5)]
    flow = torch.zeros(2, 5, 5)
    flow[0].fill_(1.0)
    cfg = AugmentationConfig(
        enabled=True,
        resize=None,
        crop_size=None,
        horizontal_flip_prob=0.0,
        temporal_reverse_prob=0.0,
        color_mode="none",
        affine={
            "enabled": True,
            "probability": 1.0,
            "degrees": [90.0, 90.0],
            "scale": [1.0, 1.0],
            "translate": [0.0, 0.0],
        },
    )
    batch = {"frames": frames, "masks": {"text_mask": torch.ones(1, 5, 5)}, "flows": {"flow_gt": flow}, "meta": {}}

    out = apply_clip_transforms(batch, cfg)

    assert torch.allclose(out["flow_gt"][0], torch.zeros(5, 5), atol=1e-6)
    assert torch.allclose(out["flow_gt"][1], torch.ones(5, 5), atol=1e-6)
    assert out["masks"]["text_mask"].shape == (1, 5, 5)
    assert out["meta"]["transform_state"]["affine"]["angle_degrees"] == 90.0
