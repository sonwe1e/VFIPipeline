from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import torch


@dataclass
class RuntimeState:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    distributed: bool = False


class RuntimeBackend:
    name = "base"
    distributed_backend = "gloo"

    def __init__(self, amp_dtype: str = "fp32") -> None:
        if amp_dtype not in {"fp32", "fp16", "bf16"}:
            raise ValueError("amp_dtype must be one of: fp32, fp16, bf16")
        self.amp_dtype = amp_dtype
        self.device = torch.device("cpu")

    def set_device(self, local_rank: int) -> None:
        del local_rank

    def seed_device(self, seed: int) -> None:
        torch.manual_seed(seed)

    def autocast_context(self) -> Any:
        return nullcontext()

    def create_grad_scaler(self) -> Any:
        return torch.amp.GradScaler("cuda", enabled=False)

    def synchronize(self) -> None:
        return None

    def memory_stats(self) -> dict[str, Any]:
        return {}

    def supports_distributed(self) -> bool:
        return True


class CpuBackend(RuntimeBackend):
    name = "cpu"
    distributed_backend = "gloo"


class CudaBackend(RuntimeBackend):
    name = "cuda"
    distributed_backend = "nccl"

    def __init__(self, amp_dtype: str = "fp32") -> None:
        super().__init__(amp_dtype)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA backend requested but torch.cuda.is_available() is false")
        self.device = torch.device("cuda")

    def set_device(self, local_rank: int) -> None:
        torch.cuda.set_device(local_rank)
        self.device = torch.device("cuda", local_rank)

    def seed_device(self, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    def autocast_context(self) -> Any:
        if self.amp_dtype == "fp32":
            return nullcontext()
        dtype = torch.float16 if self.amp_dtype == "fp16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def create_grad_scaler(self) -> Any:
        return torch.amp.GradScaler("cuda", enabled=self.amp_dtype == "fp16")

    def synchronize(self) -> None:
        torch.cuda.synchronize(self.device)

    def memory_stats(self) -> dict[str, Any]:
        return {
            "allocated": torch.cuda.memory_allocated(self.device),
            "reserved": torch.cuda.memory_reserved(self.device),
        }


class AscendBackend(RuntimeBackend):
    name = "npu"
    distributed_backend = "hccl"

    def __init__(self, amp_dtype: str = "fp32") -> None:
        super().__init__(amp_dtype)
        try:
            import torch_npu  # noqa: F401
        except Exception as exc:
            raise RuntimeError("Ascend NPU backend requires torch_npu to be installed") from exc
        self.device = torch.device("npu")

    def set_device(self, local_rank: int) -> None:
        torch.npu.set_device(local_rank)  # type: ignore[attr-defined]
        self.device = torch.device("npu", local_rank)

    def seed_device(self, seed: int) -> None:
        torch.npu.manual_seed_all(seed)  # type: ignore[attr-defined]

    def autocast_context(self) -> Any:
        if self.amp_dtype == "fp32":
            return nullcontext()
        dtype = torch.float16 if self.amp_dtype == "fp16" else torch.bfloat16
        return torch.autocast(device_type="npu", dtype=dtype)

    def create_grad_scaler(self) -> Any:
        try:
            from torch_npu.npu.amp import GradScaler

            return GradScaler(enabled=self.amp_dtype == "fp16")
        except Exception:
            return torch.amp.GradScaler("cuda", enabled=False)

    def synchronize(self) -> None:
        torch.npu.synchronize(self.device)  # type: ignore[attr-defined]

    def memory_stats(self) -> dict[str, Any]:
        try:
            return {
                "allocated": torch.npu.memory_allocated(self.device),  # type: ignore[attr-defined]
                "reserved": torch.npu.memory_reserved(self.device),  # type: ignore[attr-defined]
            }
        except Exception:
            return {}


def create_backend(name: str, amp_dtype: str = "fp32") -> RuntimeBackend:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        else:
            name = "cpu"
    if name == "cuda":
        return CudaBackend(amp_dtype)
    if name in {"npu", "ascend"}:
        return AscendBackend(amp_dtype)
    if name == "cpu":
        return CpuBackend(amp_dtype)
    raise ValueError(f"Unknown runtime backend {name!r}")


@contextmanager
def distributed_if_needed(backend: RuntimeBackend, state: RuntimeState) -> Iterator[None]:
    if not state.distributed:
        yield
        return
    torch.distributed.init_process_group(backend=backend.distributed_backend)
    try:
        yield
    finally:
        torch.distributed.destroy_process_group()
