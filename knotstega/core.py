from __future__ import annotations

from dataclasses import dataclass
import numpy as np

_DCT_CACHE: dict[int, np.ndarray] = {}
def _dct_matrix(n: int) -> np.ndarray:
    if n not in _DCT_CACHE:
        k = np.arange(n)[:, None]; x = np.arange(n)[None, :]
        mat = np.cos(np.pi * (x + 0.5) * k / n) * np.sqrt(2.0 / n)
        mat[0] *= 1.0 / np.sqrt(2.0)
        _DCT_CACHE[n] = mat
    return _DCT_CACHE[n]
def dctn(x: np.ndarray) -> np.ndarray:
    m = _dct_matrix(x.shape[-1]); return m @ x @ m.T
def idctn(x: np.ndarray) -> np.ndarray:
    m = _dct_matrix(x.shape[-1]); return m.T @ x @ m

from .config import KNOTConfig
from .ecc import SparseSystematicCodec, crc16_bits
from .keying import carrier_schedule
from .router import attack_aware_score, carrier_features, routing_score
from .wavelet import haar2d, ihaar2d, rgb_to_ycbcr, ycbcr_to_rgb


def _wrap_angle(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _nearest_coset(phi: np.ndarray, dither: np.ndarray, bit: np.ndarray, step: float) -> np.ndarray:
    offset = dither * step + bit * (step * 0.5)
    return offset + np.round((phi - offset) / step) * step


def _coset_distances(phi: np.ndarray, dither: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    q0 = _nearest_coset(phi, dither, np.zeros_like(phi), step)
    q1 = _nearest_coset(phi, dither, np.ones_like(phi), step)
    return np.abs(_wrap_angle(phi - q0)), np.abs(_wrap_angle(phi - q1))


@dataclass
class EmbedResult:
    stego: np.ndarray
    codeword: np.ndarray
    active_mask: np.ndarray
    pair_energy_error: float
    modified_carriers: int


@dataclass
class DecodeResult:
    payload: np.ndarray
    crc_ok: bool
    syndrome_weight: int
    iterations: int
    llr: np.ndarray
    raw_codeword: np.ndarray


class KNOTStega:
    def __init__(self, config: KNOTConfig):
        config.validate()
        self.cfg = config
        self.codec = SparseSystematicCodec(
            payload_bits=config.payload_bits,
            code_bits=config.code_bits,
            key=config.key,
        )

    def _analysis(self, rgb: np.ndarray):
        rgb = np.asarray(rgb, dtype=np.float64)
        if rgb.shape != (self.cfg.image_size, self.cfg.image_size, 3):
            raise ValueError(f"expected image shape {(self.cfg.image_size, self.cfg.image_size, 3)}")
        y, cb, cr = rgb_to_ycbcr(np.clip(rgb, 0.0, 1.0))
        if self.cfg.carrier_bank == "dct_mid":
            coeff = dctn(y)
            ll, lh = coeff[0::2, 0::2], coeff[0::2, 1::2]
            hl, hh = coeff[1::2, 0::2], coeff[1::2, 1::2]
            feats = carrier_features(ll, lh, hl, y)
            scores = routing_score(
                feats, np.asarray(self.cfg.router_weights), self.cfg.router_bias, self.cfg.router_mode
            )
            return y, cb, cr, None, None, None, None, ll, lh, hl, hh, scores
        ll1, lh1, hl1, hh1 = haar2d(y)
        if self.cfg.carrier_bank == "dct_mid":
            coeff = np.empty((self.cfg.image_size, self.cfg.image_size), dtype=np.float64)
            coeff[0::2, 0::2] = ll
            coeff[0::2, 1::2] = lh_flat.reshape(lh.shape)
            coeff[1::2, 0::2] = hl_flat.reshape(hl.shape)
            coeff[1::2, 1::2] = hh
            stego_y = idctn(coeff)
        elif self.cfg.carrier_bank == "level1_haar":
            ll, lh, hl, hh = ll1, lh1, hl1, hh1
        else:
            ll, lh, hl, hh = haar2d(ll1)
        feats = carrier_features(ll, lh, hl, y)
        scores = routing_score(
            feats, np.asarray(self.cfg.router_weights), self.cfg.router_bias, self.cfg.router_mode
        )
        if (
            self.cfg.router_mode == "cssr"
            and self.cfg.attack_aware_profile != "none"
            and self.cfg.attack_aware_strength > 0.0
        ):
            robust_scores = attack_aware_score(ll, lh, hl, y, self.cfg.attack_aware_profile)
            alpha = float(self.cfg.attack_aware_strength)
            scores = (1.0 - alpha) * scores + alpha * robust_scores
        return y, cb, cr, ll1, lh1, hl1, hh1, ll, lh, hl, hh, scores

    def _schedule(self, carrier_count: int):
        key = "public-fixed-schedule" if self.cfg.public_schedule else self.cfg.key
        return carrier_schedule(
            key, carrier_count, self.cfg.code_bits, self.cfg.candidate_repeats
        )

    def embed(self, cover: np.ndarray, payload: np.ndarray) -> EmbedResult:
        y, cb, cr, ll1, lh1, hl1, hh1, ll, lh, hl, hh, scores = self._analysis(cover)
        codeword = self.codec.encode(payload)
        positions, bit_indices, dithers = self._schedule(lh.size)
        flat_score = scores.reshape(-1)
        candidate_scores = flat_score[positions]
        active = np.zeros(positions.size, dtype=bool)
        # Equal carrier budget per coded bit makes the channel code well conditioned.
        for bit_id in range(self.cfg.code_bits):
            group = np.flatnonzero(bit_indices == bit_id)
            order = group[np.argsort(candidate_scores[group])]
            active[order[-self.cfg.active_repeats :]] = True

        lh_flat = lh.reshape(-1).copy()
        hl_flat = hl.reshape(-1).copy()
        pos = positions[active]
        bits = codeword[bit_indices[active]].astype(np.float64)
        ds = dithers[active]
        a = lh_flat[pos]
        b = hl_flat[pos]
        radius = np.sqrt(a * a + b * b)
        phi = np.arctan2(b, a)
        target = _nearest_coset(phi, ds, bits, self.cfg.phase_step)
        delta = _wrap_angle(target - phi)
        target = phi + delta
        before_energy = a * a + b * b
        if self.cfg.transport == "additive":
            # Same selected carriers and codeword as KNPT, but an additive
            # residual changes pair energy. The runner calibrates its strength
            # to the full model's PSNR on a held-out calibration subset.
            target_a = radius * np.cos(target)
            target_b = radius * np.sin(target)
            scale = float(self.cfg.additive_strength)
            radial = float(self.cfg.additive_radial_bias)
            lh_flat[pos] = a + scale * (target_a - a + radial * target_a)
            hl_flat[pos] = b + scale * (target_b - b + radial * target_b)
        else:
            lh_flat[pos] = radius * np.cos(target)
            hl_flat[pos] = radius * np.sin(target)
        after_energy = lh_flat[pos] ** 2 + hl_flat[pos] ** 2
        energy_error = float(np.max(np.abs(before_energy - after_energy))) if pos.size else 0.0
        if self.cfg.carrier_bank == "dct_mid":
            coeff = np.empty((self.cfg.image_size, self.cfg.image_size), dtype=np.float64)
            coeff[0::2, 0::2] = ll
            coeff[0::2, 1::2] = lh_flat.reshape(lh.shape)
            coeff[1::2, 0::2] = hl_flat.reshape(hl.shape)
            coeff[1::2, 1::2] = hh
            stego_y = idctn(coeff)
        elif self.cfg.carrier_bank == "level1_haar":
            stego_y = ihaar2d(ll, lh_flat.reshape(lh.shape), hl_flat.reshape(hl.shape), hh)
        else:
            stego_ll1 = ihaar2d(ll, lh_flat.reshape(lh.shape), hl_flat.reshape(hl.shape), hh)
            stego_y = ihaar2d(stego_ll1, lh1, hl1, hh1)
        stego = ycbcr_to_rgb(stego_y, cb, cr)
        return EmbedResult(
            stego=stego,
            codeword=codeword,
            active_mask=active,
            pair_energy_error=energy_error,
            modified_carriers=int(active.sum()),
        )

    def decode(self, received: np.ndarray) -> DecodeResult:
        _, _, _, _, _, _, _, _, lh, hl, _, scores = self._analysis(received)
        positions, bit_indices, dithers = self._schedule(lh.size)
        a = lh.reshape(-1)[positions]
        b = hl.reshape(-1)[positions]
        phi = np.arctan2(b, a)
        d0, d1 = _coset_distances(phi, dithers, self.cfg.phase_step)
        radius = np.sqrt(a * a + b * b)
        phase_margin = np.abs(d1 - d0) / (self.cfg.phase_step * 0.5 + 1e-8)
        strength = np.tanh(radius / (np.median(radius) + 1e-8))
        route = 0.25 + 0.75 * scores.reshape(-1)[positions]
        if self.cfg.reliability_weighting:
            sample_llr = (d1 - d0) * (0.2 + phase_margin) * strength * route
        else:
            sample_llr = d1 - d0
        llr = np.zeros(self.cfg.code_bits, dtype=np.float64)
        for bit_id in range(self.cfg.code_bits):
            vals = sample_llr[bit_indices == bit_id]
            # Group-wise trimming is independently switchable for ablation.
            vals = np.sort(vals)
            trim = int(self.cfg.trim_extremes)
            if trim:
                vals = vals[trim:-trim]
            llr[bit_id] = vals.sum() / (np.sqrt(vals.size) + 1e-8)
        raw = (llr < 0).astype(np.uint8)
        if self.cfg.decoder_mode == "raw_systematic":
            information = raw[: self.cfg.payload_bits + 16]
            payload = information[: self.cfg.payload_bits]
            report_payload = payload
            report_crc_ok = bool(np.array_equal(
                information[self.cfg.payload_bits :], crc16_bits(payload)
            ))
            report_syndrome = int(self.codec.syndrome(raw).sum())
            report_iterations = 0
        else:
            report = self.codec.decode(llr)
            report_payload = report.payload
            report_crc_ok = report.crc_ok
            report_syndrome = report.syndrome_weight
            report_iterations = report.iterations
        return DecodeResult(
            payload=report_payload,
            crc_ok=report_crc_ok,
            syndrome_weight=report_syndrome,
            iterations=report_iterations,
            llr=llr,
            raw_codeword=raw,
        )
