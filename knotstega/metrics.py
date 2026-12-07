from __future__ import annotations

import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))
    return 99.0 if mse == 0.0 else float(10.0 * np.log10(1.0 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("arrays must have the same shape for SSIM")
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    if a.ndim == 2:
        axes = (0, 1)
    elif a.ndim == 3:
        axes = (0, 1)
    else:
        raise ValueError("SSIM expects a 2D image or 3D image with channels")
    mu_a = np.mean(a, axis=axes)
    mu_b = np.mean(b, axis=axes)
    sigma_a = np.mean((a - mu_a) ** 2, axis=axes)
    sigma_b = np.mean((b - mu_b) ** 2, axis=axes)
    sigma_ab = np.mean((a - mu_a) * (b - mu_b), axis=axes)
    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a ** 2 + mu_b ** 2 + c1) * (sigma_a + sigma_b + c2)
    score = numerator / np.maximum(denominator, 1e-12)
    return float(np.mean(score))


def bit_error_rate(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.uint8).reshape(-1)
    b = np.asarray(b, dtype=np.uint8).reshape(-1)
    if a.size != b.size:
        raise ValueError("bit vectors have different lengths")
    return float(np.mean(a != b))


def wrong_key_advantage(correct_ber: float, wrong_key_ber: float) -> float:
    return float(abs(0.5 - wrong_key_ber) - abs(0.5 - correct_ber))
