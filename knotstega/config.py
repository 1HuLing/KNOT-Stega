from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class KNOTConfig:
    image_size: int = 256
    payload_bits: int = 48
    code_bits: int = 128
    candidate_repeats: int = 30
    active_repeats: int = 28
    phase_step: float = 1.45
    router_weights: Sequence[float] = (0.1272962376, 0.9593267105, -0.2086042203, 0.9594486734, -0.2966307303)
    router_bias: float = -0.4752285838
    router_mode: str = "cssr"
    attack_aware_profile: str = "none"
    attack_aware_strength: float = 0.0
    seed: int = 20260823
    key: str = "tpami-knot-stega-pilot"
    num_images: int = 12
    dataset_root: str | None = None
    attacks: Sequence[str] = (
        "clean", "jpeg75", "blur07", "noise002", "resize075", "cropout10"
    )
    transport: str = "knpt"
    additive_strength: float = 0.75
    additive_radial_bias: float = 0.0
    reliability_weighting: bool = True
    trim_extremes: int = 2
    decoder_mode: str = "sparse_syndrome"
    carrier_bank: str = "level2_haar"
    public_schedule: bool = False

    def validate(self) -> None:
        if self.image_size < 32 or self.image_size % 2:
            raise ValueError("image_size must be even and at least 32")
        if self.payload_bits + 16 > self.code_bits:
            raise ValueError("code_bits must be at least payload plus CRC length")
        if self.code_bits <= 0 or self.code_bits % 2:
            raise ValueError("code_bits must be a positive even integer")
        if self.active_repeats > self.candidate_repeats:
            raise ValueError("active_repeats cannot exceed candidate_repeats")
        carriers = (self.image_size // 4) ** 2
        required = self.code_bits * self.candidate_repeats
        if required > carriers:
            raise ValueError(f"configuration needs {required} unique carriers, only {carriers} exist")
        if len(tuple(self.router_weights)) != 5:
            raise ValueError("router_weights must contain five values")
        if self.router_mode not in {"cssr", "uniform", "energy_heuristic"}:
            raise ValueError("router_mode must be cssr, uniform, or energy_heuristic")
        if not 0.05 <= self.phase_step <= 1.6:
            raise ValueError("phase_step is outside the supported range")
        if self.attack_aware_profile not in {"none", "balanced", "jpeg_blur_resize", "resize_focus", "jpeg_focus"}:
            raise ValueError("attack_aware_profile must be one of: none, balanced, jpeg_blur_resize, resize_focus, jpeg_focus")
        if not 0.0 <= float(self.attack_aware_strength) <= 1.0:
            raise ValueError("attack_aware_strength must be within [0, 1]")
        if self.dataset_root is not None and not str(self.dataset_root).strip():
            raise ValueError("dataset_root cannot be empty when provided")
        if self.transport not in {"knpt", "additive"}:
            raise ValueError("transport must be knpt or additive")
        if not 0.0 < float(self.additive_strength) <= 3.0:
            raise ValueError("additive_strength must be within (0, 3]")
        if not 0.0 <= float(self.additive_radial_bias) <= 1.0:
            raise ValueError("additive_radial_bias must be within [0, 1]")
        if not 0 <= int(self.trim_extremes) * 2 < self.candidate_repeats:
            raise ValueError("trim_extremes must retain at least one candidate per coded bit")
        if self.decoder_mode not in {"sparse_syndrome", "raw_systematic"}:
            raise ValueError("decoder_mode must be sparse_syndrome or raw_systematic")
        if self.carrier_bank not in {"level2_haar", "level1_haar", "dct_mid"}:
            raise ValueError("unsupported carrier_bank")

    @classmethod
    def from_json(cls, path: str | Path) -> "KNOTConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        allowed = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in data.items() if k in allowed})
        cfg.validate()
        return cfg

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
