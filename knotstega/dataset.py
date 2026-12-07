from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def procedural_images(count: int, size: int, seed: int) -> list[np.ndarray]:
    """Deterministic small image set with gradients, edges, blobs and textures."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    x = xx / max(size - 1, 1)
    y = yy / max(size - 1, 1)
    images: list[np.ndarray] = []
    for i in range(count):
        phase = rng.uniform(0, 2 * np.pi, size=3)
        freq = rng.uniform(1.0, 7.0, size=3)
        base = np.stack([
            0.30 + 0.45 * x,
            0.25 + 0.50 * y,
            0.30 + 0.25 * (x + y),
        ], axis=-1)
        waves = np.stack([
            np.sin(2 * np.pi * (freq[c] * x + (c + 1) * y) + phase[c])
            for c in range(3)
        ], axis=-1)
        image = base + 0.09 * waves
        for _ in range(5):
            cx, cy = rng.uniform(0, 1, size=2)
            sigma = rng.uniform(0.025, 0.14)
            color = rng.uniform(0.05, 0.95, size=3)
            blob = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma * sigma))[..., None]
            image = image * (1 - 0.40 * blob) + color * (0.40 * blob)
        for _ in range(4):
            x0, x1 = sorted(rng.integers(0, size, size=2))
            y0, y1 = sorted(rng.integers(0, size, size=2))
            if x1 > x0 and y1 > y0:
                image[y0:y1, x0:x1] = 0.75 * image[y0:y1, x0:x1] + 0.25 * rng.random(3)
        image += rng.normal(0.0, 0.012 + i * 0.0004, image.shape)
        images.append(np.clip(image, 0.0, 1.0))
    return images


def directory_images(root: str | Path, count: int, size: int) -> list[np.ndarray]:
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"dataset_root does not exist or is not a directory: {root_path}")
    supported = {".png", ".jpg", ".jpeg", ".pgm", ".bmp", ".tif", ".tiff"}
    files = sorted(
        path for path in root_path.iterdir()
        if path.is_file() and path.suffix.lower() in supported
    )
    if len(files) < count:
        raise ValueError(f"requested {count} images, but only found {len(files)} in {root_path}")
    images: list[np.ndarray] = []
    for path in files[:count]:
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float64) / 255.0
            images.append(arr)
    return images
