from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import numpy as np

from benchmark import run_benchmark
from knotstega import KNOTConfig


def objective(result: dict) -> float:
    summary = result["summary"]
    attacks = [k for k in summary if k != "clean"]
    ber = np.mean([summary[k]["mean_payload_ber"] for k in attacks])
    psnr_db = summary["clean"]["mean_psnr_db"]
    wrong_key = np.mean([abs(summary[k]["mean_wrong_key_ber"] - 0.5) for k in summary])
    return float(-ber + 0.015 * min(psnr_db, 50.0) - 0.25 * wrong_key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Black-box calibration of CSSR weights")
    parser.add_argument("--config", default="configs/toy.json")
    parser.add_argument("--output", default="configs/router_calibrated.json")
    parser.add_argument("--trials", type=int, default=12)
    args = parser.parse_args()
    base = KNOTConfig.from_json(args.config)
    # Calibration uses a small deterministic subset to remain CPU friendly.
    base = replace(base, num_images=min(6, base.num_images))
    rng = np.random.default_rng(base.seed + 91)
    best_cfg, best_score = base, -np.inf
    history = []
    center = np.asarray(base.router_weights, dtype=np.float64)
    for trial in range(args.trials):
        weights = center if trial == 0 else center + rng.normal(0.0, 0.45, size=center.shape)
        bias = base.router_bias if trial == 0 else float(base.router_bias + rng.normal(0.0, 0.25))
        cfg = replace(base, router_weights=weights.tolist(), router_bias=bias)
        result = run_benchmark(cfg)
        score = objective(result)
        history.append({"trial": trial, "score": score, "weights": weights.tolist(), "bias": bias})
        if score > best_score:
            best_cfg, best_score = cfg, score
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(best_cfg)
    payload["calibration"] = {"objective": best_score, "history": history}
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"best objective={best_score:.6f}; wrote {output}")


if __name__ == "__main__":
    main()

