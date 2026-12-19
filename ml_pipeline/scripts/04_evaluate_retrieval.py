"""Stage 4: Evaluate distilled Turkish students vs MobileCLIP2-S0 English Oracle & qualitative check."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.metrics import compute_retrieval_metrics
from src.model import TurkishTextStudent


def load_pairs(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.inference_mode()
def evaluate_checkpoint(
    ckpt_path: Path,
    processed_dir: Path,
    cache_dir: Path,
    device: str,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    backbone = ckpt["backbone"]
    max_len = ckpt["max_length"]

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = TurkishTextStudent(
        backbone_name=backbone,
        embed_dim=ckpt["embed_dim"],
        projection_hidden_dim=ckpt["projection_hidden_dim"],
        dropout=0.0,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    fp32_mb = round((n_params * 4) / (1024 * 1024), 2)

    # Measure single-query CPU latency (representative baseline before ONNX INT8)
    sample_enc = tokenizer(
        ["sahilde koşan kahverengi köpek"],
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    for _ in range(5):
        _ = model(sample_enc["input_ids"], sample_enc["attention_mask"])
    t0 = time.perf_counter()
    n_runs = 40
    for _ in range(n_runs):
        _ = model(sample_enc["input_ids"], sample_enc["attention_mask"])
    cpu_latency_ms = round(((time.perf_counter() - t0) / n_runs) * 1000.0, 2)

    model = model.to(device)
    results = {
        "checkpoint": str(ckpt_path),
        "backbone": backbone,
        "best_epoch": ckpt["epoch"],
        "params_m": round(n_params / 1e6, 2),
        "fp32_size_mb": fp32_mb,
        "pytorch_cpu_query_ms": cpu_latency_ms,
        "splits": {},
    }

    for split in ("val", "test_f30k", "test_tasviret"):
        pairs = load_pairs(processed_dir / f"{split}_pairs.jsonl")
        unique_imgs = np.load(cache_dir / f"{split}_unique_img_embeds.npy").astype(np.float32)
        img_indices = np.load(cache_dir / f"{split}_pair_img_indices.npy")

        captions = [p["caption_tr"] for p in pairs]
        chunks = []
        for start in range(0, len(captions), 256):
            enc = tokenizer(
                captions[start : start + 256],
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            z = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            chunks.append(z.cpu().numpy())
        text_embeds = np.concatenate(chunks, axis=0)

        metrics = compute_retrieval_metrics(
            text_embeds, unique_imgs, text_to_image_index=img_indices
        )
        results["splits"][split] = {k: round(v, 4) for k, v in metrics.items()}

    # Qualitative Turkish natural query check on test_f30k (1,000 images)
    f30k_pairs = load_pairs(processed_dir / "test_f30k_pairs.jsonl")
    first_caption_by_img: dict[int, str] = {}
    for p in f30k_pairs:
        first_caption_by_img.setdefault(p["img_idx"], p["caption_tr"])
    f30k_imgs = np.load(cache_dir / "test_f30k_unique_img_embeds.npy").astype(np.float32)

    sample_queries = [
        "sahilde koşan köpek",
        "bisiklet süren çocuk",
        "gitar çalan adam",
        "karlı dağda kayak yapan insan",
        "mutfakta yemek hazırlayan kadın",
    ]
    enc = tokenizer(
        sample_queries,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    q_embeds = model(enc["input_ids"].to(device), enc["attention_mask"].to(device)).cpu().numpy()
    sims = q_embeds @ f30k_imgs.T

    qualitative = []
    for qi, q_text in enumerate(sample_queries):
        top3 = np.argsort(-sims[qi])[:3]
        qualitative.append(
            {
                "query_tr": q_text,
                "top3_matches": [
                    {
                        "img_idx": int(idx),
                        "cosine": round(float(sims[qi, idx]), 4),
                        "gt_caption_tr": first_caption_by_img.get(int(idx), ""),
                    }
                    for idx in top3
                ],
            }
        )
    results["qualitative_f30k_samples"] = qualitative
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="One or more best_student.pt checkpoints to evaluate and compare",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"
    processed_dir = Path(cfg["paths"]["processed_dir"])
    cache_dir = Path(cfg["paths"]["teacher_cache_dir"])

    teacher_stats_path = cache_dir / "teacher_cache_stats.json"
    teacher_stats = (
        json.loads(teacher_stats_path.read_text(encoding="utf-8"))
        if teacher_stats_path.exists()
        else {}
    )

    report = {
        "english_oracle_mobileclip2_s0": {
            "val": teacher_stats.get("val", {}).get("mobileclip2_en_oracle"),
            "test_f30k": teacher_stats.get("test_f30k", {}).get("mobileclip2_en_oracle"),
        },
        "models": {},
    }

    for ckpt_path in args.checkpoints:
        name = ckpt_path.parent.name
        print(f"\nEvaluating {name} ({ckpt_path}) ...")
        res = evaluate_checkpoint(ckpt_path, processed_dir, cache_dir, device)
        report["models"][name] = res
        print(f"  test_f30k    : {res['splits']['test_f30k']}")
        print(f"  test_tasviret: {res['splits']['test_tasviret']}")

    bench_dir = Path(cfg["paths"]["benchmark_dir"])
    bench_dir.mkdir(parents=True, exist_ok=True)
    out_file = bench_dir / "ml_eval.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full evaluation report to {out_file.resolve()}")


if __name__ == "__main__":
    main()
