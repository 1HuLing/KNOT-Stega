from __future__ import annotations

import numpy as np


def _robust_zscore(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    scale = np.median(np.abs(x - med)) * 1.4826 + 1e-8
    return np.clip((x - med) / scale, -4.0, 4.0)


def carrier_features(
    ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Cover-only features used by the counterfactual survival--slack router."""
    radius = np.sqrt(lh * lh + hl * hl) + 1e-8
    # Mid-band energy: enough signal to survive, but penalize very large rotations.
    log_energy = np.log(radius)
    gx = np.abs(np.roll(ll, -1, axis=1) - ll)
    gy = np.abs(np.roll(ll, -1, axis=0) - ll)
    texture = gx + gy
    # Phase stability proxy under attenuation of high-frequency components.
    phase = np.arctan2(hl, lh)
    atten_lh = 0.82 * lh + 0.04 * np.roll(lh, 1, axis=1)
    atten_hl = 0.82 * hl + 0.04 * np.roll(hl, 1, axis=0)
    phase2 = np.arctan2(atten_hl, atten_lh)
    survival = np.cos(phase2 - phase)
    # Clipping slack is evaluated per 2x2 spatial block.
    slack_full = np.minimum(y, 1.0 - y)
    block_h = y.shape[0] // ll.shape[0]
    block_w = y.shape[1] // ll.shape[1]
    if block_h * ll.shape[0] != y.shape[0] or block_w * ll.shape[1] != y.shape[1]:
        raise ValueError("router feature maps must evenly tile the luma image")
    slack = slack_full.reshape(ll.shape[0], block_h, ll.shape[1], block_w).min(axis=(1, 3))
    # Extremely weak pairs are unstable after quantization.
    weak_penalty = -1.0 / (radius + np.quantile(radius, 0.35) + 1e-6)
    feats = np.stack(
        [_robust_zscore(log_energy), _robust_zscore(texture),
         _robust_zscore(survival), _robust_zscore(slack),
         _robust_zscore(weak_penalty)], axis=-1
    )
    return feats


def router_score(features: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    logits = np.tensordot(features, weights, axes=([-1], [0])) + float(bias)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))


def routing_score(
    features: np.ndarray, weights: np.ndarray, bias: float, mode: str
) -> np.ndarray:
    """Return CSSR or a preregistered router-ablation baseline score map."""
    if mode == "cssr":
        return router_score(features, weights, bias)
    if mode == "uniform":
        # Removes every cover-conditioned routing signal at both endpoints.
        return np.full(features.shape[:2], 0.5, dtype=np.float64)
    if mode == "energy_heuristic":
        # Conventional strength-only routing, with no survival/slack diagnostics.
        return 1.0 / (1.0 + np.exp(-np.clip(features[..., 0], -20.0, 20.0)))
    raise ValueError(f"unknown router mode: {mode}")


def attack_aware_score(
    ll: np.ndarray,
    lh: np.ndarray,
    hl: np.ndarray,
    y: np.ndarray,
    profile: str,
) -> np.ndarray:
    radius = np.sqrt(lh * lh + hl * hl) + 1e-8
    log_energy = _robust_zscore(np.log(radius))
    phase = np.arctan2(hl, lh)
    atten_lh = 0.82 * lh + 0.04 * np.roll(lh, 1, axis=1)
    atten_hl = 0.82 * hl + 0.04 * np.roll(hl, 1, axis=0)
    phase2 = np.arctan2(atten_hl, atten_lh)
    survival = _robust_zscore(np.cos(phase2 - phase))

    gx = np.abs(np.roll(ll, -1, axis=1) - ll)
    gy = np.abs(np.roll(ll, -1, axis=0) - ll)
    texture = _robust_zscore(-(gx + gy))
    resize_consistency = _robust_zscore(-(np.abs(np.roll(gx, 1, axis=1) - gx) + np.abs(np.roll(gy, 1, axis=0) - gy)))

    slack_full = np.minimum(y, 1.0 - y)
    block_h = y.shape[0] // ll.shape[0]
    block_w = y.shape[1] // ll.shape[1]
    slack = slack_full.reshape(ll.shape[0], block_h, ll.shape[1], block_w).min(axis=(1, 3))
    slack = _robust_zscore(slack)

    if profile == "balanced":
        mix = 0.22 * log_energy + 0.26 * survival + 0.18 * slack + 0.16 * texture + 0.18 * resize_consistency
    elif profile == "jpeg_blur_resize":
        mix = 0.24 * log_energy + 0.32 * survival + 0.12 * slack + 0.10 * texture + 0.22 * resize_consistency
    elif profile == "jpeg_focus":
        mix = 0.30 * log_energy + 0.36 * survival + 0.18 * slack + 0.06 * texture + 0.10 * resize_consistency
    elif profile == "resize_focus":
        mix = 0.18 * log_energy + 0.22 * survival + 0.10 * slack + 0.12 * texture + 0.38 * resize_consistency
    else:
        return np.full(ll.shape, 0.5, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(mix, -20.0, 20.0)))
