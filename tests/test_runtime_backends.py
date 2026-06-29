import pytest
import torch

from vfipipeline.runtime.backends import CpuBackend, create_backend


def test_cpu_backend_rejects_invalid_amp_dtype():
    with pytest.raises(ValueError, match="amp_dtype"):
        CpuBackend("fp8")


def test_create_backend_auto_returns_available_local_backend():
    backend = create_backend("auto", "fp32")
    assert backend.name in {"cpu", "cuda"}
    assert isinstance(backend.device, torch.device)


def test_create_backend_rejects_unknown_backend_name():
    with pytest.raises(ValueError, match="Unknown runtime backend"):
        create_backend("tpu", "fp32")
