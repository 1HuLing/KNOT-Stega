from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from knotstega import KNOTConfig, KNOTStega
from knotstega.attacks import apply_attack
from knotstega.dataset import procedural_images
from knotstega.metrics import bit_error_rate, psnr


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)).save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/toy.json")
    parser.add_argument("--output", default="outputs/demo")
    args = parser.parse_args()
    cfg = KNOTConfig.from_json(args.config)
    rng = np.random.default_rng(cfg.seed)
    cover = procedural_images(1, cfg.image_size, cfg.seed)[0]
    payload = rng.integers(0, 2, size=cfg.payload_bits, dtype=np.uint8)
    model = KNOTStega(cfg)
    embedded = model.embed(cover, payload)
    attacked = apply_attack(embedded.stego, "jpeg75", rng)
    decoded = model.decode(attacked)
    out = Path(args.output)
    save_image(out / "cover.png", cover)
    save_image(out / "stego.png", embedded.stego)
    save_image(out / "residual_x12.png", np.clip(0.5 + 12 * (embedded.stego - cover), 0, 1))
    save_image(out / "attacked_jpeg75.png", attacked)
    print(f"PSNR: {psnr(cover, embedded.stego):.3f} dB")
    print(f"Payload BER after JPEG75: {bit_error_rate(payload, decoded.payload):.6f}")
    print(f"CRC: {decoded.crc_ok}; syndrome weight: {decoded.syndrome_weight}")
    print(f"max pair-energy error: {embedded.pair_energy_error:.3e}")


if __name__ == "__main__":
    main()

