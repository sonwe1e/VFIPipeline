import pytest
import torch

from vfipipeline.models.adapters import DefaultOutputAdapter, StrictDictOutputAdapter


def test_strict_dict_output_adapter_accepts_semantic_dict_of_dict():
    pred = torch.zeros(1, 3, 4, 4)
    flow = torch.zeros(1, 2, 4, 4)
    adapter = StrictDictOutputAdapter()

    out = adapter({"scale1": {"imgt_pred": pred, "flowt_0": flow}})

    assert out["scale1"]["imgt_pred"] is pred
    assert out["scale1"]["flowt_0"] is flow


def test_strict_dict_output_adapter_rejects_tuple_and_flat_dict():
    adapter = StrictDictOutputAdapter()

    with pytest.raises(TypeError, match="dict-like"):
        adapter((torch.zeros(1, 3, 4, 4),))

    with pytest.raises(TypeError, match="outputs.scale1"):
        adapter({"scale1": torch.zeros(1, 3, 4, 4)})


def test_default_output_adapter_keeps_smoke_tuple_mapping():
    adapter = DefaultOutputAdapter()
    first = torch.zeros(1, 3, 4, 4)
    second = torch.ones(1, 3, 2, 2)

    out = adapter((first, second))

    assert out["scale1"]["imgt_pred"] is first
    assert out["scale2"]["imgt_pred"] is second
