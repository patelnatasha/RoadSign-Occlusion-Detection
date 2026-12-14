"""GTSRB loading and synthetic road-sign occlusion generation."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision.datasets import GTSRB


def add_synthetic_occlusion(image: Image.Image, rng: random.Random) -> Image.Image:
    """Overlay a synthetic leaf, mud splash, or graffiti-like mark."""
    image = image.convert("RGBA")
    width, height = image.size
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    kind = rng.choice(("leaf", "mud", "graffiti"))
    count = rng.randint(2, 5) if kind != "graffiti" else rng.randint(3, 7)

    for _ in range(count):
        x = rng.randint(0, max(0, width - 1))
        y = rng.randint(0, max(0, height - 1))
        radius = rng.randint(max(3, width // 18), max(5, width // 7))

        if kind == "leaf":
            color = rng.choice([
                (35, 90, 35, 220), (65, 115, 30, 210),
                (115, 85, 25, 215), (25, 70, 25, 220)
            ])
            draw.ellipse((x-radius, y-radius//2, x+radius, y+radius//2),
                         fill=color, outline=(20, 55, 20, 230), width=2)
            draw.line((x-radius, y, x+radius, y), fill=(190, 170, 100, 220), width=1)
        elif kind == "mud":
            color = rng.choice([
                (75, 48, 28, 225), (105, 72, 42, 220),
                (55, 42, 30, 230)
            ])
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
        else:
            color = rng.choice([
                (220, 35, 35, 220), (25, 25, 25, 230),
                (30, 90, 210, 210), (240, 210, 30, 220)
            ])
            x2 = rng.randint(0, width - 1)
            y2 = rng.randint(0, height - 1)
            draw.line((x, y, x2, y2), fill=color, width=rng.randint(2, 5))

    # A subtle transparent composite keeps the original sign partly visible.
    return Image.alpha_composite(image, overlay).convert("RGB")


class OccludedGTSRB(Dataset):
    """Wrap a GTSRB dataset and return (image_tensor, class_id, occluded_flag)."""

    def __init__(self, base_dataset, indices=None, training=False,
                 occlusion_probability=0.65, seed=1234, image_size=64):
        self.base_dataset = base_dataset
        self.indices = list(range(len(base_dataset))) if indices is None else list(indices)
        self.training = training
        self.occlusion_probability = occlusion_probability
        self.seed = seed
        self.image_size = image_size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        source_index = self.indices[item]
        image, label = self.base_dataset[source_index]
        image = image.convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )

        # Validation/test augmentation is deterministic for reproducibility.
        rng = random.Random(self.seed + source_index if not self.training
                           else random.randrange(0, 2**31))
        is_occluded = rng.random() < self.occlusion_probability
        if is_occluded:
            image = add_synthetic_occlusion(image, rng)

        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        tensor = (tensor - 0.5) / 0.5
        return tensor, int(label), torch.tensor(float(is_occluded))


def build_datasets(data_dir="data", seed=42, image_size=64):
    """Download/load GTSRB and create train, validation and test datasets."""
    train_base = GTSRB(root=data_dir, split="train", download=True)
    test_base = GTSRB(root=data_dir, split="test", download=True)

    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(train_base), generator=generator).tolist()
    split_at = int(0.8 * len(permutation))
    train_indices, val_indices = permutation[:split_at], permutation[split_at:]

    train_ds = OccludedGTSRB(
        train_base, train_indices, training=True,
        occlusion_probability=0.65, seed=seed, image_size=image_size
    )
    val_ds = OccludedGTSRB(
        train_base, val_indices, training=False,
        occlusion_probability=0.50, seed=seed + 1, image_size=image_size
    )
    test_ds = OccludedGTSRB(
        test_base, training=False, occlusion_probability=0.50,
        seed=seed + 2, image_size=image_size
    )
    return train_ds, val_ds, test_ds
