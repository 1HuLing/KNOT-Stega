from __future__ import annotations

import numpy as np


def _moments(x: np.ndarray) -> list[float]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    mean = float(np.mean(x))
    centered = x - mean
    var = float(np.mean(centered * centered)) + 1e-12
    return [
        mean,
        float(np.mean(np.abs(x))),
        float(np.sqrt(var)),
        float(np.mean(centered ** 3) / var ** 1.5),
        float(np.mean(centered ** 4) / var ** 2),
        float(np.quantile(np.abs(x), 0.50)),
        float(np.quantile(np.abs(x), 0.90)),
        float(np.quantile(np.abs(x), 0.99)),
    ]


def residual_features(rgb: np.ndarray) -> np.ndarray:
    """Compact residual co-occurrence proxy for a pilot steganalysis audit.

    This is intentionally labeled a proxy; publication experiments should add
    SRNet/SiaStegNet and standard spatial-rich-model ensembles.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    filters = [
        y[:, 1:] - y[:, :-1],
        y[1:, :] - y[:-1, :],
        y[1:, 1:] - y[:-1, :-1],
        y[1:, :-1] - y[:-1, 1:],
        y[1:-1, 1:-1] * 4 - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:],
    ]
    feats: list[float] = []
    for residual in filters:
        feats.extend(_moments(residual))
        q = np.clip(np.rint(residual * 255.0), -3, 3).astype(np.int8)
        if q.shape[1] > 1:
            pairs = (q[:, :-1].astype(np.int16) + 3) * 7 + (q[:, 1:].astype(np.int16) + 3)
            hist = np.bincount(pairs.reshape(-1), minlength=49).astype(np.float64)
            hist /= hist.sum() + 1e-12
            feats.extend(hist.tolist())
    return np.asarray(feats, dtype=np.float64)


def fit_logistic(x: np.ndarray, y: np.ndarray, steps: int = 600, lr: float = 0.08, l2: float = 0.02):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean, scale = x.mean(0), x.std(0) + 1e-8
    z = np.clip((x - mean) / scale, -8, 8)
    w = np.zeros(z.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        logits = np.clip(z @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-logits))
        err = p - y
        w -= lr * ((z.T @ err) / len(y) + l2 * w)
        b -= lr * float(err.mean())
    return mean, scale, w, b


def predict_logistic(model, x: np.ndarray) -> np.ndarray:
    mean, scale, w, b = model
    z = np.clip((np.asarray(x) - mean) / scale, -8, 8)
    logits = np.clip(z @ w + b, -30, 30)
    return 1.0 / (1.0 + np.exp(-logits))


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    pos = score[y_true == 1]
    neg = score[y_true == 0]
    if not len(pos) or not len(neg):
        raise ValueError("AUC requires both classes")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))

