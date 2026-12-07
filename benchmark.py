from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np

from knotstega import KNOTConfig, KNOTStega
from knotstega.attacks import apply_attack
from knotstega.dataset import directory_images, procedural_images
from knotstega.metrics import bit_error_rate, psnr, ssim
from knotstega.steganalysis import roc_auc


def _seed_from_parts(*parts: object) -> int:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\0")
    return int.from_bytes(h.digest()[:8], "little", signed=False)


def _summarize_rows(rows: list[dict], attacks: list[str]) -> dict:
    summary = {}
    for attack in attacks:
        group = [r for r in rows if r["attack"] == attack]
        summary[attack] = {
            "mean_embed_psnr_db": float(np.mean([r["embed_psnr_db"] for r in group])),
            "mean_embed_ssim": float(np.mean([r["embed_ssim"] for r in group])),
            "mean_attack_psnr_db": float(np.mean([r["attack_psnr_db"] for r in group])),
            "mean_attack_ssim": float(np.mean([r["attack_ssim"] for r in group])),
            "mean_post_attack_psnr_db": float(np.mean([r["post_attack_psnr_db"] for r in group])),
            "mean_post_attack_ssim": float(np.mean([r["post_attack_ssim"] for r in group])),
            "mean_payload_ber": float(np.mean([r["payload_ber"] for r in group])),
            "crc_success_rate": float(np.mean([r["crc_ok"] for r in group])),
            "mean_receiver_bit_auc": float(np.mean([r["receiver_bit_auc"] for r in group])),
            "mean_wrong_key_ber": float(np.mean([r["wrong_key_ber"] for r in group])),
            "wrong_key_crc_false_accept_rate": float(np.mean([r["wrong_key_crc_ok"] for r in group])),
        }
    return summary


def _per_image_summary(rows: list[dict], attacks: list[str]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for attack in attacks:
        attack_rows = [r for r in rows if r["attack"] == attack]
        by_image: dict[int, list[dict]] = defaultdict(list)
        for row in attack_rows:
            by_image[int(row["image"])].append(row)
        grouped[attack] = []
        for image_id in sorted(by_image):
            image_rows = by_image[image_id]
            grouped[attack].append(
                {
                    "image": image_id,
                    "samples": len(image_rows),
                    "mean_payload_ber": float(np.mean([r["payload_ber"] for r in image_rows])),
                    "crc_success_rate": float(np.mean([r["crc_ok"] for r in image_rows])),
                    "mean_syndrome_weight": float(np.mean([r["syndrome_weight"] for r in image_rows])),
                    "mean_receiver_bit_auc": float(np.mean([r["receiver_bit_auc"] for r in image_rows])),
                    "mean_wrong_key_ber": float(np.mean([r["wrong_key_ber"] for r in image_rows])),
                    "wrong_key_crc_false_accept_rate": float(np.mean([r["wrong_key_crc_ok"] for r in image_rows])),
                    "mean_embed_psnr_db": float(np.mean([r["embed_psnr_db"] for r in image_rows])),
                    "mean_embed_ssim": float(np.mean([r["embed_ssim"] for r in image_rows])),
                    "mean_attack_psnr_db": float(np.mean([r["attack_psnr_db"] for r in image_rows])),
                    "mean_attack_ssim": float(np.mean([r["attack_ssim"] for r in image_rows])),
                    "mean_post_attack_psnr_db": float(np.mean([r["post_attack_psnr_db"] for r in image_rows])),
                    "mean_post_attack_ssim": float(np.mean([r["post_attack_ssim"] for r in image_rows])),
                }
            )
    return grouped


def _aggregate_runs(results: list[dict], attacks: list[str]) -> dict:
    metric_names = [
        "mean_embed_psnr_db",
        "mean_embed_ssim",
        "mean_attack_psnr_db",
        "mean_attack_ssim",
        "mean_post_attack_psnr_db",
        "mean_post_attack_ssim",
        "mean_payload_ber",
        "crc_success_rate",
        "mean_receiver_bit_auc",
        "mean_wrong_key_ber",
        "wrong_key_crc_false_accept_rate",
    ]
    aggregate = {}
    for attack in attacks:
        aggregate[attack] = {}
        for metric in metric_names:
            values = [run["summary"][attack][metric] for run in results]
            aggregate[attack][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
    return aggregate


def _capacity_summary(cfg: KNOTConfig) -> dict:
    pixels = int(cfg.image_size) * int(cfg.image_size)
    return {
        "payload_bits": int(cfg.payload_bits),
        "code_bits": int(cfg.code_bits),
        "payload_bpp": float(cfg.payload_bits / pixels),
        "code_bpp": float(cfg.code_bits / pixels),
    }


def _fidelity_summary(rows: list[dict]) -> dict:
    return {
        "embed_psnr_db": float(np.mean([r["embed_psnr_db"] for r in rows])),
        "embed_ssim": float(np.mean([r["embed_ssim"] for r in rows])),
    }


def run_benchmark_once(cfg: KNOTConfig, wrong_key_trials: int = 1) -> dict:
    if cfg.dataset_root:
        images = directory_images(cfg.dataset_root, cfg.num_images, cfg.image_size)
        evidence_level = "real-image pilot on external dataset directory; not a SOTA claim"
        image_source = {"type": "directory", "root": cfg.dataset_root}
    else:
        images = procedural_images(cfg.num_images, cfg.image_size, cfg.seed)
        evidence_level = "procedural small-scale pilot; not a SOTA claim"
        image_source = {"type": "procedural"}
    model = KNOTStega(cfg)
    if wrong_key_trials < 1:
        raise ValueError("wrong_key_trials must be at least one")
    # Keep a bounded model batch in memory. Large one-shot lists can exhaust
    # CPU workers, while constructing a model for every image leaks allocator
    # state and is substantially slower.
    wrong_models = [
        KNOTStega(replace(cfg, key=f"{cfg.key}-wrong-{trial}"))
        for trial in range(wrong_key_trials)
    ]
    rows = []
    energy_errors = []
    start = time.perf_counter()
    for image_id, cover in enumerate(images):
        payload_rng = np.random.default_rng(
            _seed_from_parts(cfg.seed, cfg.key, image_id, "payload")
        )
        payload = payload_rng.integers(0, 2, size=cfg.payload_bits, dtype=np.uint8)
        emb = model.embed(cover, payload)
        energy_errors.append(emb.pair_energy_error)
        embed_psnr_db = psnr(cover, emb.stego)
        embed_ssim = ssim(cover, emb.stego)
        for attack in cfg.attacks:
            # Attack-specific RNGs make each evaluation reproducible and order-independent.
            attack_rng = np.random.default_rng(
                _seed_from_parts(cfg.seed, cfg.key, image_id, attack, "attack")
            )
            attacked = apply_attack(emb.stego, attack, attack_rng)
            dec = model.decode(attacked)
            wrong_decodes = [wrong_model.decode(attacked) for wrong_model in wrong_models]
            rows.append({
                "image": image_id,
                "attack": attack,
                "seed": int(cfg.seed),
                "embed_psnr_db": embed_psnr_db,
                "embed_ssim": embed_ssim,
                "attack_psnr_db": psnr(emb.stego, attacked),
                "attack_ssim": ssim(emb.stego, attacked),
                "post_attack_psnr_db": psnr(cover, attacked),
                "post_attack_ssim": ssim(cover, attacked),
                "payload_ber": bit_error_rate(payload, dec.payload),
                "crc_ok": bool(dec.crc_ok),
                "syndrome_weight": int(dec.syndrome_weight),
                "receiver_bit_auc": roc_auc(emb.codeword, -dec.llr),
                "wrong_key_ber": float(np.mean([bit_error_rate(payload, wrong.payload) for wrong in wrong_decodes])),
                "wrong_key_crc_ok": float(np.mean([wrong.crc_ok for wrong in wrong_decodes])),
            })
    return {
        "method": "KNOT-Stega pilot",
        "evidence_level": evidence_level,
        "config": cfg.__dict__,
        "image_source": image_source,
        "capacity_summary": _capacity_summary(cfg),
        "fidelity_summary": _fidelity_summary(rows),
        "summary": _summarize_rows(rows, list(cfg.attacks)),
        "per_image_summary": _per_image_summary(rows, list(cfg.attacks)),
        "per_image": rows,
        "invariants": {"max_pair_energy_error": float(np.max(energy_errors))},
        "runtime_seconds": time.perf_counter() - start,
        "environment": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()},
    }


def _override_attacks(base_attacks: list[str], jpeg_qualities: list[int] | None) -> list[str]:
    if not jpeg_qualities:
        return base_attacks
    other_attacks = [attack for attack in base_attacks if not attack.startswith("jpeg")]
    jpeg_attacks = [f"jpeg{quality}" for quality in jpeg_qualities]
    return ["clean", *jpeg_attacks, *[a for a in other_attacks if a != "clean"]]


def run_benchmark(
    cfg: KNOTConfig, seeds: list[int] | None = None, wrong_key_trials: int = 1
) -> dict:
    seeds = seeds or [int(cfg.seed)]
    results = []
    all_rows = []
    start = time.perf_counter()
    for seed in seeds:
        run_cfg = replace(cfg, seed=int(seed))
        result = run_benchmark_once(run_cfg, wrong_key_trials=wrong_key_trials)
        results.append(result)
        all_rows.extend(result["per_image"])
    attacks = list(cfg.attacks)
    benchmark_result = {
        "method": "KNOT-Stega pilot",
        "evidence_level": results[0]["evidence_level"],
        "config": cfg.__dict__,
        "image_source": results[0]["image_source"],
        "capacity_summary": results[0]["capacity_summary"],
        "fidelity_summary": _fidelity_summary(all_rows),
        "seeds": seeds,
        "wrong_key_trials_per_image": int(wrong_key_trials),
        "summary": _summarize_rows(all_rows, attacks),
        "aggregate_summary": _aggregate_runs(results, attacks),
        "per_image_summary": _per_image_summary(all_rows, attacks),
        "per_image": all_rows,
        "runs": [
            {
                "seed": run["config"]["seed"],
                "summary": run["summary"],
                "invariants": run["invariants"],
                "runtime_seconds": run["runtime_seconds"],
            }
            for run in results
        ],
        "invariants": {
            "max_pair_energy_error": float(max(run["invariants"]["max_pair_energy_error"] for run in results))
        },
        "runtime_seconds": time.perf_counter() - start,
        "environment": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()},
    }
    return benchmark_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/toy.json")
    parser.add_argument("--output", default="outputs/toy_results.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--jpeg-qualities", type=int, nargs="+", default=None)
    parser.add_argument("--wrong-key-trials", type=int, default=1)
    parser.add_argument("--num-images", type=int, default=None)
    args = parser.parse_args()
    cfg = KNOTConfig.from_json(args.config)
    if args.num_images is not None:
        if args.num_images < 1:
            raise ValueError("num_images must be positive")
        cfg = replace(cfg, num_images=args.num_images)
    attacks = _override_attacks(list(cfg.attacks), args.jpeg_qualities)
    cfg = replace(cfg, attacks=tuple(attacks))
    result = run_benchmark(
        cfg, seeds=args.seeds, wrong_key_trials=args.wrong_key_trials
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    if len(result["seeds"]) > 1:
        print(json.dumps(result["aggregate_summary"], indent=2))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
