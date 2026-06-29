from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterator

from torch.utils.data import Sampler

from vfipipeline.config.schema import SourceConfig

from .dataset import ManifestVfiDataset


@dataclass
class SamplerState:
    epoch: int = 0
    consumed: int = 0


class StatefulSamplerMixin:
    epoch: int
    consumed: int
    num_samples: int

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self.epoch = epoch
            self.consumed = 0

    def advance(self, count: int) -> None:
        self.consumed = min(self.num_samples, self.consumed + int(count))

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "consumed": self.consumed}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch = int(state.get("epoch", 0))
        self.consumed = int(state.get("consumed", 0))


class DeterministicIndexSampler(StatefulSamplerMixin, Sampler[int]):
    """Deterministic with-replacement sampler for synthetic/smoke datasets."""

    def __init__(
        self,
        dataset_size: int,
        samples_per_epoch: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        self.dataset_size = dataset_size
        self.samples_per_epoch = samples_per_epoch
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0
        self.consumed = 0
        self.num_samples = math.ceil(samples_per_epoch / world_size)
        self.total_size = self.num_samples * world_size

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        global_indices = [rng.randrange(self.dataset_size) for _ in range(self.total_size)]
        rank_indices = global_indices[self.rank : self.total_size : self.world_size]
        return iter(rank_indices[self.consumed :])

    def __len__(self) -> int:
        return max(0, self.num_samples - self.consumed)


class DistributedEvalSampler(Sampler[int]):
    """Deterministic full-coverage sampler for validation/test.

    Each dataset index appears on exactly one rank. Uneven rank lengths are
    intentional because evaluation gathers records after local loops complete.
    """

    def __init__(self, dataset_size: int, rank: int = 0, world_size: int = 1) -> None:
        if dataset_size < 0:
            raise ValueError("dataset_size must be non-negative")
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        if rank < 0 or rank >= world_size:
            raise ValueError("rank must be in [0, world_size)")
        self.dataset_size = dataset_size
        self.rank = rank
        self.world_size = world_size
        self.indices = list(range(rank, dataset_size, world_size))

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


class HierarchicalDistributedSampler(StatefulSamplerMixin, Sampler[int]):
    """Deterministic distributed sampler with source -> video -> clip sampling."""

    def __init__(
        self,
        dataset: ManifestVfiDataset,
        sources: list[SourceConfig],
        samples_per_epoch: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        replacement: bool = True,
    ) -> None:
        if not replacement:
            raise ValueError("v1 hierarchical sampler supports with-replacement sampling")
        self.dataset = dataset
        self.sources = sources
        self.samples_per_epoch = samples_per_epoch
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.replacement = replacement
        self.epoch = 0
        self.consumed = 0
        self.num_samples = math.ceil(samples_per_epoch / world_size)
        self.total_size = self.num_samples * world_size
        self.source_names = [src.name for src in sources]
        weights = [src.weight for src in sources]
        total = sum(weights)
        if total <= 0:
            raise ValueError("source weights must sum to positive")
        self.source_probs = [w / total for w in weights]
        for name in self.source_names:
            if name not in dataset.source_to_indices and name not in dataset.source_to_compact_videos:
                raise ValueError(f"source {name!r} has no samples in dataset")

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        global_indices: list[int] = []
        source_to_videos: dict[str, list[tuple[str, list[int] | int]]] = {}
        for source in self.source_names:
            explicit_videos: dict[str, list[int]] = {}
            for idx in self.dataset.source_to_indices.get(source, []):
                clip = self.dataset.get_clip(idx)
                explicit_videos.setdefault(clip.video_id, []).append(idx)
            options: list[tuple[str, list[int] | int]] = [("explicit", indices) for indices in explicit_videos.values()]
            for video_index in self.dataset.source_to_compact_videos.get(source, []):
                options.append(("compact", video_index))
            source_to_videos[source] = options

        for _ in range(self.total_size):
            source = rng.choices(self.source_names, weights=self.source_probs, k=1)[0]
            videos = source_to_videos[source]
            kind, payload = rng.choice(videos)
            if kind == "explicit":
                global_indices.append(rng.choice(payload))  # type: ignore[arg-type]
            else:
                video_index = int(payload)
                video = self.dataset.compact_video(video_index)
                global_indices.append(self.dataset.compact_global_index(video_index, rng.randrange(video.clip_count)))

        rank_indices = global_indices[self.rank : self.total_size : self.world_size]
        rank_indices = rank_indices[self.consumed :]
        return iter(rank_indices)

    def __len__(self) -> int:
        return max(0, self.num_samples - self.consumed)
