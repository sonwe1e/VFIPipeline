from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

import torch
from torch.nn import functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    mse = F.mse_loss(pred.clamp(0, 1), target.clamp(0, 1), reduction="none").flatten(start_dim=1).mean(dim=1)
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def charbonnier(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    return torch.sqrt((pred - target) ** 2 + 1e-6).flatten(start_dim=1).mean(dim=1)


def ssim(pred: torch.Tensor, target: torch.Tensor, window: int = 7) -> torch.Tensor:
    if pred.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    pad = window // 2
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    mu_x = F.avg_pool2d(pred, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, window, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(pred * pred, window, stride=1, padding=pad) - mu_x**2
    sigma_y = F.avg_pool2d(target * target, window, stride=1, padding=pad) - mu_y**2
    sigma_xy = F.avg_pool2d(pred * target, window, stride=1, padding=pad) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2))
    return score.flatten(start_dim=1).mean(dim=1)


def masked_charbonnier(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    target, mask = _match_target_and_mask(pred, target, mask)
    loss = torch.sqrt((pred - target) ** 2 + 1e-6)
    denom = mask.flatten(start_dim=1).sum(dim=1).clamp_min(1.0) * pred.shape[1]
    return (loss * mask).flatten(start_dim=1).sum(dim=1) / denom


def masked_psnr(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    target, mask = _match_target_and_mask(pred, target, mask)
    sq = (pred.clamp(0, 1) - target.clamp(0, 1)) ** 2
    denom = mask.flatten(start_dim=1).sum(dim=1).clamp_min(1.0) * pred.shape[1]
    mse = (sq * mask).flatten(start_dim=1).sum(dim=1) / denom
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def _match_target_and_mask(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if pred.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    if pred.shape[-2:] != mask.shape[-2:]:
        mask = F.interpolate(mask.float(), size=pred.shape[-2:], mode="nearest")
    if mask.shape[1] != 1:
        mask = mask[:, :1]
    return target, mask.float()


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    summary: dict[str, Any] = {
        "record_count": len(records),
        "video_count": _unique_count(records, "video_id"),
        "game_count": _unique_count(records, "game"),
    }
    numeric_keys = sorted({key for record in records for key, value in record.items() if isinstance(value, (int, float))})
    worst_by_metric: dict[str, list[tuple[str, float]]] = {}
    for key in numeric_keys:
        values = [float(record[key]) for record in records if isinstance(record.get(key), (int, float))]
        if values:
            summary.update(_summarize_values(key, values))
            video_scores = _group_average(records, key, "video_id")
            game_scores = _group_average(records, key, "game")
            summary[f"{key}_video"] = mean(video_scores.values()) if video_scores else 0.0
            summary[f"{key}_game_macro"] = mean(game_scores.values()) if game_scores else 0.0
            if _include_worst_video_metric(key):
                worst_by_metric[key] = _worst_videos(video_scores, key)
    summary["worst_videos_by_metric"] = worst_by_metric
    summary["worst_videos"] = worst_by_metric.get("psnr", [])
    return summary


def _unique_count(records: list[dict[str, Any]], key: str) -> int:
    return len({str(record[key]) for record in records if record.get(key) is not None})


def _summarize_values(key: str, values: list[float]) -> dict[str, float]:
    ordered = sorted(values)

    def percentile(p: float) -> float:
        idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
        return ordered[idx]

    return {
        f"{key}_frame": mean(values),
        f"{key}_p10": percentile(0.10),
        f"{key}_p50": percentile(0.50),
        f"{key}_p90": percentile(0.90),
    }


def _group_average(records: list[dict[str, Any]], metric_key: str, group_key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        value = record.get(metric_key)
        group = record.get(group_key)
        if isinstance(value, (int, float)) and group is not None:
            grouped[str(group)].append(float(value))
    return {key: mean(values) for key, values in grouped.items() if values}


def _worst_videos(video_scores: dict[str, float], metric_key: str, limit: int = 10) -> list[tuple[str, float]]:
    reverse = not _higher_is_better(metric_key)
    return sorted(video_scores.items(), key=lambda item: item[1], reverse=reverse)[:limit]


def _include_worst_video_metric(metric_key: str) -> bool:
    normalized = metric_key.lower()
    if normalized.startswith("load_error"):
        return False
    return True


def _higher_is_better(metric_key: str) -> bool:
    normalized = metric_key.lower()
    return "psnr" in normalized or "ssim" in normalized


def flatten_record_batches(batches: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [record for batch in batches for record in batch]


def gather_distributed_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return records
    gathered: list[list[dict[str, Any]]] = [[] for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather_object(gathered, records)
    return flatten_record_batches(gathered)
