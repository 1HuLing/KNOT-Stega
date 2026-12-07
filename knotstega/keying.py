from __future__ import annotations

import hashlib
import numpy as np


def seed_from_key(key: str, domain: str) -> int:
    digest = hashlib.sha256(f"KNOT-Stega|{domain}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def keyed_rng(key: str, domain: str) -> np.random.Generator:
    return np.random.default_rng(seed_from_key(key, domain))


def carrier_schedule(
    key: str, carrier_count: int, code_bits: int, candidate_repeats: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required = code_bits * candidate_repeats
    if required > carrier_count:
        raise ValueError("not enough unique carriers for requested schedule")
    rng = keyed_rng(key, f"schedule:{carrier_count}:{code_bits}:{candidate_repeats}")
    positions = rng.permutation(carrier_count)[:required]
    bit_indices = np.repeat(np.arange(code_bits, dtype=np.int64), candidate_repeats)
    rng.shuffle(bit_indices)
    dithers = rng.uniform(0.0, 1.0, size=required)
    return positions, bit_indices, dithers

