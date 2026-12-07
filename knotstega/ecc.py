from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .keying import keyed_rng


def crc16_bits(bits: np.ndarray) -> np.ndarray:
    """CRC-16-CCITT over a binary vector, returned MSB first."""
    reg = 0xFFFF
    for bit in np.asarray(bits, dtype=np.uint8).tolist():
        top = ((reg >> 15) & 1) ^ int(bit)
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= 0x1021
    return np.array([(reg >> i) & 1 for i in range(15, -1, -1)], dtype=np.uint8)


@dataclass
class DecodeReport:
    payload: np.ndarray
    information: np.ndarray
    codeword: np.ndarray
    syndrome_weight: int
    crc_ok: bool
    iterations: int


class SparseSystematicCodec:
    """Small systematic sparse code with normalized min-sum decoding."""

    def __init__(self, payload_bits: int, code_bits: int, key: str, column_weight: int = 3):
        self.payload_bits = payload_bits
        self.k = payload_bits + 16
        self.n = code_bits
        self.m = self.n - self.k
        if self.m < 0:
            raise ValueError("code_bits must be at least payload_bits + 16")
        rng = keyed_rng(key, f"parity:{self.n}:{self.k}")
        p = np.zeros((self.k, self.m), dtype=np.uint8)
        if self.m:
            for i in range(self.k):
                cols = rng.choice(self.m, size=min(column_weight, self.m), replace=False)
                p[i, cols] = 1
            for j in range(self.m):
                if not p[:, j].any():
                    p[int(rng.integers(0, self.k)), j] = 1
        self.p = p
        self.h = np.concatenate([p.T, np.eye(self.m, dtype=np.uint8)], axis=1)
        self.check_to_var = [np.flatnonzero(row).astype(np.int64) for row in self.h]
        self.var_to_check = [np.flatnonzero(self.h[:, j]).astype(np.int64) for j in range(self.n)]

    def encode(self, payload: np.ndarray) -> np.ndarray:
        payload = np.asarray(payload, dtype=np.uint8).reshape(-1)
        if payload.size != self.payload_bits:
            raise ValueError(f"expected {self.payload_bits} payload bits")
        info = np.concatenate([payload, crc16_bits(payload)])
        parity = (info @ self.p) & 1
        return np.concatenate([info, parity.astype(np.uint8)])

    def syndrome(self, codeword: np.ndarray) -> np.ndarray:
        return (self.h @ np.asarray(codeword, dtype=np.uint8)) & 1

    def decode(self, llr: np.ndarray, max_iter: int = 35, alpha: float = 0.80) -> DecodeReport:
        llr = np.asarray(llr, dtype=np.float64).reshape(-1)
        if llr.size != self.n:
            raise ValueError(f"expected {self.n} LLR values")
        # LLR > 0 denotes bit 0. Messages are stored in dense matrices for clarity.
        if self.m == 0:
            hard = (llr < 0).astype(np.uint8)
            info = hard[: self.k]
            payload = info[: self.payload_bits]
            return DecodeReport(payload=payload, information=info, codeword=hard,
                syndrome_weight=0, crc_ok=bool(np.array_equal(info[self.payload_bits:], crc16_bits(payload))), iterations=0)
        q = np.zeros((self.m, self.n), dtype=np.float64)
        r = np.zeros_like(q)
        for c, vars_ in enumerate(self.check_to_var):
            q[c, vars_] = llr[vars_]
        hard = (llr < 0).astype(np.uint8)
        used_iter = 0
        for used_iter in range(1, max_iter + 1):
            for c, vars_ in enumerate(self.check_to_var):
                vals = q[c, vars_]
                signs = np.where(vals >= 0, 1.0, -1.0)
                absvals = np.abs(vals)
                total_sign = float(np.prod(signs))
                if absvals.size == 1:
                    r[c, vars_[0]] = alpha * total_sign * absvals[0]
                    continue
                order = np.argsort(absvals)
                min1, min2 = absvals[order[0]], absvals[order[1]]
                for local, v in enumerate(vars_):
                    mag = min2 if local == order[0] else min1
                    r[c, v] = alpha * total_sign * signs[local] * mag
            posterior = llr.copy()
            for v, checks in enumerate(self.var_to_check):
                posterior[v] += r[checks, v].sum()
            hard = (posterior < 0).astype(np.uint8)
            if not self.syndrome(hard).any():
                break
            for c, vars_ in enumerate(self.check_to_var):
                for v in vars_:
                    q[c, v] = posterior[v] - r[c, v]
        info = hard[: self.k]
        payload = info[: self.payload_bits]
        crc_ok = bool(np.array_equal(info[self.payload_bits :], crc16_bits(payload)))
        return DecodeReport(
            payload=payload,
            information=info,
            codeword=hard,
            syndrome_weight=int(self.syndrome(hard).sum()),
            crc_ok=crc_ok,
            iterations=used_iter,
        )
