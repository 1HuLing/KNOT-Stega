from __future__ import annotations

from io import BytesIO
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _to_pil(image: np.ndarray) -> Image.Image:
    arr = np.clip(np.rint(np.asarray(image) * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _from_pil(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def apply_attack(image: np.ndarray, name: str, rng: np.random.Generator) -> np.ndarray:
    if name == "clean":
        return np.asarray(image, dtype=np.float64).copy()
    pil = _to_pil(image)
    if name.startswith("jpeg"):
        quality = int(name[4:])
        buffer = BytesIO()
        pil.save(buffer, format="JPEG", quality=quality, subsampling=0)
        buffer.seek(0)
        return _from_pil(Image.open(buffer))
    if name.startswith("webp"):
        quality = int(name[4:])
        buffer = BytesIO()
        pil.save(buffer, format="WEBP", quality=quality, method=6)
        buffer.seek(0)
        return _from_pil(Image.open(buffer))
    if name.startswith("gamma"):
        # gamma08 means exponent 0.8; gamma12 means exponent 1.2.
        exponent = int(name[5:]) / 10.0
        lut = np.asarray([np.clip(round((v / 255.0) ** exponent * 255.0), 0, 255) for v in range(256)], dtype=np.uint8)
        return _from_pil(Image.fromarray(lut[np.asarray(pil)], mode="RGB"))
    if name in {"ycbcr", "color_ycbcr", "colorspace"}:
        return _from_pil(pil.convert("YCbCr").convert("RGB"))
    if name.startswith("compose_"):
        current = np.asarray(image, dtype=np.float64)
        for component in name[len("compose_"):].split("_"):
            current = apply_attack(current, component, rng)
        return current
    if name.startswith("blur"):
        radius = int(name[4:]) / 10.0
        return _from_pil(pil.filter(ImageFilter.GaussianBlur(radius=radius)))
    if name.startswith("noise"):
        sigma = int(name[5:]) / 1000.0
        return np.clip(np.asarray(image) + rng.normal(0.0, sigma, image.shape), 0.0, 1.0)
    if name.startswith("resize"):
        scale = int(name[6:]) / 100.0
        w, h = pil.size
        small = pil.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.Resampling.BICUBIC)
        return _from_pil(small.resize((w, h), Image.Resampling.BICUBIC))
    if name.startswith("cropout"):
        frac = int(name[7:]) / 100.0
        out = np.asarray(image, dtype=np.float64).copy()
        h, w = out.shape[:2]
        ch, cw = max(1, int(h * np.sqrt(frac))), max(1, int(w * np.sqrt(frac)))
        y0 = int(rng.integers(0, h - ch + 1))
        x0 = int(rng.integers(0, w - cw + 1))
        fill = out.mean(axis=(0, 1), keepdims=True)
        out[y0:y0 + ch, x0:x0 + cw] = fill
        return out
    raise ValueError(f"unknown attack: {name}")
