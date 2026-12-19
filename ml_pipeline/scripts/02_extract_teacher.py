"""Stage 2: Pre-compute MobileCLIP2-S0 unique image & English text teacher embeddings (RTX 3060)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.metrics import compute_retrieval_metrics


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.inference_mode()
def extract_split(
    split_name: str,
    processed_dir: Path,
    cache_dir: Path,
    model: torch.nn.Module,
    preprocess,
    tokenizer,
    device: str,
    img_bs: int,
    txt_bs: int,
    hf_cache: dict,
) -> dict:
    img_meta = load_jsonl(processed_dir / f"{split_name}_images.jsonl")
    pairs = load_jsonl(processed_dir / f"{split_name}_pairs.jsonl")

    ds_name = img_meta[0]["hf_dataset"]
    hf_split = img_meta[0]["hf_split"]
    key = (ds_name, hf_split)
    if key not in hf_cache:
        hf_cache[key] = load_dataset(ds_name, split=hf_split)
    hf_ds = hf_cache[key]

    # 1) Unique image embeddings (1 forward pass per unique image!)
    img_chunks: list[np.ndarray] = []
    for start in tqdm(range(0, len(img_meta), img_bs), desc=f"Teacher IMG [{split_name}]"):
        batch_meta = img_meta[start : start + img_bs]
        tensors = [
            preprocess(hf_ds[m["row_idx"]]["image"].convert("RGB"))
            for m in batch_meta
        ]
        imgs = torch.stack(tensors).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
            feats = F.normalize(model.encode_image(imgs), p=2, dim=-1)
        img_chunks.append(feats.float().cpu().numpy())

    unique_img_embeds = np.concatenate(img_chunks, axis=0).astype(np.float32)
    np.save(cache_dir / f"{split_name}_unique_img_embeds.npy", unique_img_embeds)

    # Save img_idx pointer array for fast training/eval lookup
    img_indices = np.array([p["img_idx"] for p in pairs], dtype=np.int32)
    np.save(cache_dir / f"{split_name}_pair_img_indices.npy", img_indices)

    stats = {
        "unique_images": list(unique_img_embeds.shape),
        "img_norm_mean": float(np.linalg.norm(unique_img_embeds, axis=1).mean()),
        "img_has_nan": bool(np.isnan(unique_img_embeds).any()),
        "pairs": len(pairs),
    }

    # 2) English teacher text embeddings (when parallel EN captions exist)
    has_en = all(bool(p.get("caption_en")) for p in pairs)
    if has_en:
        en_chunks: list[np.ndarray] = []
        for start in tqdm(range(0, len(pairs), txt_bs), desc=f"Teacher EN  [{split_name}]"):
            batch_txt = [p["caption_en"] for p in pairs[start : start + txt_bs]]
            tokens = tokenizer(batch_txt).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                feats = F.normalize(model.encode_text(tokens), p=2, dim=-1)
            en_chunks.append(feats.float().cpu().numpy())

        en_embeds = np.concatenate(en_chunks, axis=0)
        # Train cache in float16 saves 50% disk/RAM; val/test kept float32
        save_dtype = np.float16 if split_name == "train" else np.float32
        np.save(cache_dir / f"{split_name}_en_embeds.npy", en_embeds.astype(save_dtype))

        stats["en_embeds"] = list(en_embeds.shape)
        stats["en_norm_mean"] = float(np.linalg.norm(en_embeds, axis=1).mean())
        stats["en_has_nan"] = bool(np.isnan(en_embeds).any())

        if split_name in ("val", "test_f30k"):
            oracle = compute_retrieval_metrics(
                en_embeds.astype(np.float32),
                unique_img_embeds,
                text_to_image_index=img_indices,
            )
            stats["mobileclip2_en_oracle"] = oracle
            print(f"[Oracle EN MobileCLIP2-S0 on {split_name}] {oracle}")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["teacher"]["arch"], pretrained=cfg["teacher"]["pretrained"]
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(cfg["teacher"]["arch"])

    processed_dir = Path(cfg["paths"]["processed_dir"])
    cache_dir = Path(cfg["paths"]["teacher_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    hf_cache: dict = {}
    all_stats = {}
    for split_name in ("train", "val", "test_f30k", "test_tasviret"):
        if not (processed_dir / f"{split_name}_images.jsonl").exists():
            print(f"[SKIP] {split_name} meta yok.")
            continue
        all_stats[split_name] = extract_split(
            split_name=split_name,
            processed_dir=processed_dir,
            cache_dir=cache_dir,
            model=model,
            preprocess=preprocess,
            tokenizer=tokenizer,
            device=device,
            img_bs=cfg["teacher"]["image_batch_size"],
            txt_bs=cfg["teacher"]["text_batch_size"],
            hf_cache=hf_cache,
        )

    if device.startswith("cuda"):
        all_stats["peak_vram_mb"] = round(
            torch.cuda.max_memory_allocated() / (1024 * 1024), 2
        )

    (cache_dir / "teacher_cache_stats.json").write_text(
        json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nTeacher extraction complete:")
    print(json.dumps(all_stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
