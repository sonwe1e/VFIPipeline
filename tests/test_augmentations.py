import random
import time

from PIL import Image

from vfipipeline.config.schema import AugmentationConfig
from vfipipeline.data.dataset import SyntheticVfiDataset


def test_motion_overlay_focus_crop_updates_typed_masks():
    random.seed(123)
    aug = AugmentationConfig(
        enabled=True,
        resize=[32, 32],
        crop_size=[24, 24],
        crop_mode="random",
        horizontal_flip_prob=0.0,
        temporal_reverse_prob=0.0,
        color_mode="none",
        overlay={"enabled": True, "text": True, "sprite": False, "words": ["TXT"], "motion_radius": 4},
        focus_crop={"enabled": True, "margin_ratio": [0.1, 0.1]},
    )
    item = SyntheticVfiDataset(length=1, size=(32, 32), augmentation=aug)[0]
    assert item["img0"].shape[-2:] == (24, 24)
    assert item["targets"]["middle"].shape[-2:] == (24, 24)
    assert item["masks"]["text_mask"].shape[-2:] == (24, 24)
    assert item["masks"]["motion_union_mask"].max() > 0
    assert item["masks"]["region_weight"].max() > 1


def test_external_sprite_overlay_updates_sprite_mask(tmp_path):
    random.seed(7)
    sprite_dir = tmp_path / "sprites"
    sprite_dir.mkdir()
    sprite = Image.new("RGBA", (12, 10), (0, 0, 0, 0))
    for x in range(2, 10):
        for y in range(2, 8):
            sprite.putpixel((x, y), (255, 0, 0, 220))
    sprite.save(sprite_dir / "weapon.png")

    aug = AugmentationConfig(
        enabled=True,
        resize=[32, 32],
        crop_size=None,
        crop_mode="center",
        horizontal_flip_prob=0.0,
        temporal_reverse_prob=0.0,
        color_mode="none",
        overlay={
            "enabled": True,
            "text": False,
            "sprite": True,
            "sprite_dirs": [str(sprite_dir)],
            "alpha_range": [0.8, 0.8],
            "scale_range": [1.2, 1.2],
            "rotation_range": [10, 10],
            "motion_radius": 2,
        },
    )
    item = SyntheticVfiDataset(length=1, size=(32, 32), augmentation=aug)[0]
    assert item["masks"]["sprite_mask"].max() > 0
    assert item["masks"]["motion_union_mask"].max() > 0
    assert item["masks"]["region_weight"].max() > 1


def test_text_overlay_uses_text_file_and_font_fallback(tmp_path):
    random.seed(11)
    text_file = tmp_path / "words.txt"
    text_file.write_text("BOSS\nCOMBO\n", encoding="utf-8")
    aug = AugmentationConfig(
        enabled=True,
        resize=[32, 32],
        crop_size=None,
        crop_mode="center",
        horizontal_flip_prob=0.0,
        temporal_reverse_prob=0.0,
        color_mode="none",
        overlay={
            "enabled": True,
            "text": True,
            "sprite": False,
            "text_file": str(text_file),
            "font_paths": [str(tmp_path / "missing.ttf")],
            "font_size": 12,
            "alpha_range": [0.9, 0.9],
        },
    )
    item = SyntheticVfiDataset(length=1, size=(32, 32), augmentation=aug)[0]
    assert item["masks"]["text_mask"].max() > 0


def test_augmentation_smoke_runtime_is_bounded():
    random.seed(1234)
    aug = AugmentationConfig(
        enabled=True,
        resize=[32, 32],
        crop_size=[24, 24],
        crop_mode="random",
        horizontal_flip_prob=0.5,
        temporal_reverse_prob=0.5,
        color_mode="consistent",
        color_jitter_strength=0.05,
        overlay={"enabled": True, "text": True, "sprite": True, "words": ["TXT"], "motion_radius": 3},
        focus_crop={"enabled": True, "margin_ratio": [0.1, 0.2]},
    )
    dataset = SyntheticVfiDataset(length=8, size=(32, 32), augmentation=aug)
    start = time.perf_counter()
    for index in range(len(dataset)):
        item = dataset[index]
        assert item["img0"].shape[-2:] == (24, 24)
    assert time.perf_counter() - start < 10.0
