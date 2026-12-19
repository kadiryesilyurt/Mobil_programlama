"""Stage 6: Verify PyTorch FP32 vs ONNX INT8 numerical parity, Recall@K, latency, & export Dart tokenizer fixtures."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import open_clip
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.metrics import compute_retrieval_metrics
from src.model import TurkishTextStudent


def load_pairs(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_images_meta(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ckpt_path = args.checkpoint or (Path(cfg["paths"]["checkpoint_dir"]) / "best_student.pt")
    export_dir = Path(cfg["paths"]["mobile_export_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    cache_dir = Path(cfg["paths"]["teacher_cache_dir"])

    manifest = json.loads((export_dir / "model_manifest.json").read_text(encoding="utf-8"))
    vision_onnx_path = export_dir / manifest["vision_model"]
    text_onnx_path = export_dir / manifest["text_model"]
    backbone = manifest["student_backbone"]
    max_len = int(manifest["max_text_length"])

    # --- 1) Text Encoder Parity (PyTorch FP32 vs ONNX INT8) ---
    ckpt = torch.load(ckpt_path, map_location="cpu")
    pt_student = TurkishTextStudent(
        backbone_name=backbone,
        embed_dim=int(ckpt["embed_dim"]),
        projection_hidden_dim=int(ckpt["projection_hidden_dim"]),
        dropout=0.0,
    ).eval()
    pt_student.load_state_dict(ckpt["state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(backbone)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    text_sess = ort.InferenceSession(
        str(text_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    # Latency benchmark (single Turkish query, CPU)
    sample_enc = tokenizer(
        ["geçen yaz sahilde koşan kahverengi köpek"],
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="np",
    )
    ort_inputs = {
        "input_ids": sample_enc["input_ids"].astype(np.int64),
        "attention_mask": sample_enc["attention_mask"].astype(np.int64),
    }
    for _ in range(10):
        _ = text_sess.run(None, ort_inputs)
    t0 = time.perf_counter()
    n_runs = 100
    for _ in range(n_runs):
        _ = text_sess.run(None, ort_inputs)
    text_ort_ms = round(((time.perf_counter() - t0) / n_runs) * 1000.0, 2)

    # Pairwise cosine parity on 200 test_f30k Turkish queries + full Recall@K on test_f30k & test_tasviret
    f30k_pairs = load_pairs(processed_dir / "test_f30k_pairs.jsonl")
    f30k_imgs = np.load(cache_dir / "test_f30k_unique_img_embeds.npy").astype(np.float32)
    f30k_idx = np.load(cache_dir / "test_f30k_pair_img_indices.npy")

    sample_200 = [p["caption_tr"] for p in f30k_pairs[:200]]
    enc_200 = tokenizer(
        sample_200, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt"
    )
    with torch.inference_mode():
        pt_200 = pt_student(enc_200["input_ids"], enc_200["attention_mask"]).numpy()
    ort_200 = text_sess.run(
        None,
        {
            "input_ids": enc_200["input_ids"].numpy().astype(np.int64),
            "attention_mask": enc_200["attention_mask"].numpy().astype(np.int64),
        },
    )[0]
    text_cos_sim = (pt_200 * ort_200).sum(axis=-1)

    def encode_ort_all(captions: list[str]) -> np.ndarray:
        chunks = []
        for s in range(0, len(captions), 128):
            e = tokenizer(
                captions[s : s + 128],
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="np",
            )
            out = text_sess.run(
                None,
                {
                    "input_ids": e["input_ids"].astype(np.int64),
                    "attention_mask": e["attention_mask"].astype(np.int64),
                },
            )[0]
            chunks.append(out.astype(np.float32))
        return np.concatenate(chunks, axis=0)

    f30k_ort_text = encode_ort_all([p["caption_tr"] for p in f30k_pairs])
    f30k_metrics = compute_retrieval_metrics(f30k_ort_text, f30k_imgs, f30k_idx)

    tas_pairs = load_pairs(processed_dir / "test_tasviret_pairs.jsonl")
    tas_imgs = np.load(cache_dir / "test_tasviret_unique_img_embeds.npy").astype(np.float32)
    tas_idx = np.load(cache_dir / "test_tasviret_pair_img_indices.npy")
    tas_ort_text = encode_ort_all([p["caption_tr"] for p in tas_pairs])
    tas_metrics = compute_retrieval_metrics(tas_ort_text, tas_imgs, tas_idx)

    # --- 2) Vision Encoder Parity (PyTorch FP32 vs ONNX INT8 on 32 real test images) ---
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["teacher"]["arch"], pretrained=cfg["teacher"]["pretrained"]
    )
    clip_model.eval().cpu()
    vision_sess = ort.InferenceSession(
        str(vision_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    f30k_meta = load_images_meta(processed_dir / "test_f30k_images.jsonl")[:32]
    hf_test = load_dataset(f30k_meta[0]["hf_dataset"], split=f30k_meta[0]["hf_split"])
    imgs_tensor = torch.stack(
        [preprocess(hf_test[m["row_idx"]]["image"].convert("RGB")) for m in f30k_meta]
    )
    with torch.inference_mode():
        pt_vis = F.normalize(clip_model.encode_image(imgs_tensor), p=2, dim=-1).numpy()

    ort_vis = vision_sess.run(None, {"pixel_values": imgs_tensor.numpy().astype(np.float32)})[0]
    vis_cos_sim = (pt_vis * ort_vis).sum(axis=-1)

    # Single-image Vision CPU latency
    one_img = imgs_tensor[:1].numpy().astype(np.float32)
    for _ in range(3):
        _ = vision_sess.run(None, {"pixel_values": one_img})
    t0 = time.perf_counter()
    for _ in range(20):
        _ = vision_sess.run(None, {"pixel_values": one_img})
    vis_ort_ms = round(((time.perf_counter() - t0) / 20.0) * 1000.0, 2)

    # --- 3) Export Dart WordPiece Tokenizer Parity Fixtures (for Faz 4 flutter test) ---
    parity_texts = [
        "sahilde koşan köpek",
        "İSTANBUL IŞIKLI BOĞAZ MANZARASI",
        "geçen yaz 2025 tatilinde çektiğimiz fotoğraflar",
        "Çiçekler, ağaçlar ve güneşli bir gün!",
        "ekran görüntüsü whatsapp fiş faturası",
        "kırmızı elbise giyen küçük kız çocuğu",
        "karlı dağda kayak yapan insanlar",
        "gitar çalan uzun saçlı adam",
        "mutfakta yemek hazırlayan kadın",
        "otobüs durağında bekleyen yolcular",
        "gece şehir ışıkları ve köprü",
        "kahve fincanı ve dizüstü bilgisayar masada",
        "kedi pencere kenarında uyuyor",
        "Üniversite mezuniyet töreni KTÜ Trabzon",
        "bisiklet süren iki çocuk parkta",
    ]
    fixtures = []
    for text in parity_texts:
        enc = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="np",
        )
        fixtures.append(
            {
                "text": text,
                "input_ids": enc["input_ids"][0].tolist(),
                "attention_mask": enc["attention_mask"][0].tolist(),
            }
        )
    fixture_path = Path("../mobile_app/test/fixtures/tokenizer_parity_cases.json")
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text(
        json.dumps(fixtures, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    parity_report = {
        "model_manifest": manifest,
        "text_encoder_int8": {
            "fp32_vs_int8_cosine_mean": round(float(text_cos_sim.mean()), 5),
            "fp32_vs_int8_cosine_min": round(float(text_cos_sim.min()), 5),
            "cpu_single_query_ms": text_ort_ms,
            "test_f30k": {k: round(v, 4) for k, v in f30k_metrics.items()},
            "test_tasviret": {k: round(v, 4) for k, v in tas_metrics.items()},
        },
        "vision_encoder_int8": {
            "fp32_vs_int8_cosine_mean": round(float(vis_cos_sim.mean()), 5),
            "fp32_vs_int8_cosine_min": round(float(vis_cos_sim.min()), 5),
            "cpu_single_image_ms": vis_ort_ms,
        },
        "tokenizer_parity_fixture_count": len(fixtures),
    }

    bench_path = Path(cfg["paths"]["benchmark_dir"]) / "onnx_parity.json"
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(
        json.dumps(parity_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== ONNX INT8 Parity & Benchmark Report ===")
    print(json.dumps(parity_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
