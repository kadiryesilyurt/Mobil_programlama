"""Stage 3: Train lightweight Turkish Student Text Encoder on cached MobileCLIP2-S0 embeddings."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.losses import CrossModalDistillationLoss
from src.metrics import compute_retrieval_metrics
from src.model import TurkishTextStudent


def load_captions(jsonl_path: Path) -> list[str]:
    with jsonl_path.open("r", encoding="utf-8") as f:
        return [json.loads(line)["caption_tr"] for line in f if line.strip()]


def load_split_tensors(
    processed_dir: Path,
    cache_dir: Path,
    split: str,
    tokenizer,
    max_len: int,
) -> dict:
    captions_tr = load_captions(processed_dir / f"{split}_pairs.jsonl")
    encoded = tokenizer(
        captions_tr,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    img_indices = np.load(cache_dir / f"{split}_pair_img_indices.npy")
    unique_imgs = np.load(cache_dir / f"{split}_unique_img_embeds.npy")
    en_path = cache_dir / f"{split}_en_embeds.npy"
    en_embeds = np.load(en_path) if en_path.exists() else None

    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "img_indices": torch.from_numpy(img_indices.astype(np.int64)),
        "unique_imgs": unique_imgs.astype(np.float32),
        "en_embeds": en_embeds,
    }


@torch.inference_mode()
def encode_all_texts(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    device: str,
    batch_size: int = 512,
    use_fp16: bool = True,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    n = input_ids.size(0)
    for start in range(0, n, batch_size):
        ids = input_ids[start : start + batch_size].to(device, non_blocking=True)
        mask = attention_mask[start : start + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_fp16 and device.startswith("cuda")):
            z = model(ids, mask)
        chunks.append(z.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backbone", type=str, default=None, help="Override student backbone HF id")
    parser.add_argument("--exp-name", type=str, default=None, help="Override checkpoint folder name")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    backbone = args.backbone or cfg["student"]["backbone"]
    exp_name = args.exp_name or Path(cfg["paths"]["checkpoint_dir"]).name
    epochs = args.epochs or cfg["training"]["epochs"]

    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(cfg["training"]["fp16"] and device.startswith("cuda"))
    torch.manual_seed(cfg["project"]["seed"])
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg["project"]["seed"])

    print(f"=== Distillation Run: {exp_name} | backbone={backbone} | device={device} | fp16={use_fp16} ===")
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    max_len = cfg["student"]["max_length"]

    processed_dir = Path(cfg["paths"]["processed_dir"])
    cache_dir = Path(cfg["paths"]["teacher_cache_dir"])

    print("Pre-tokenizing Turkish captions...")
    t0 = time.perf_counter()
    train_data = load_split_tensors(processed_dir, cache_dir, "train", tokenizer, max_len)
    val_data = load_split_tensors(processed_dir, cache_dir, "val", tokenizer, max_len)
    print(f"Pre-tokenized train={train_data['input_ids'].size(0)}, val={val_data['input_ids'].size(0)} in {time.perf_counter() - t0:.1f}s")

    # Keep unique image table on GPU (~59 MB for 29K x 512 fp32) for zero-copy lookup!
    train_unique_imgs_gpu = torch.from_numpy(train_data["unique_imgs"]).to(device)
    train_en_cpu = torch.from_numpy(train_data["en_embeds"])  # float16 [145K, 512] ~148 MB

    train_ds = TensorDataset(
        train_data["input_ids"],
        train_data["attention_mask"],
        train_data["img_indices"],
        torch.arange(train_data["input_ids"].size(0), dtype=torch.long),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        drop_last=True,
        pin_memory=device.startswith("cuda"),
    )

    model = TurkishTextStudent(
        backbone_name=backbone,
        embed_dim=cfg["student"]["embed_dim"],
        projection_hidden_dim=cfg["student"]["projection_hidden_dim"],
        dropout=cfg["student"]["dropout"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Student parameters: {n_params / 1e6:.2f}M")

    lw = cfg["training"]["loss_weights"]
    criterion = CrossModalDistillationLoss(
        w_mse=lw["mse"],
        w_cosine=lw["cosine"],
        w_infonce=lw["infonce"],
        temperature=cfg["training"]["temperature"],
    )

    # Differential LR: gentle on pretrained Turkish BERT, faster on fresh MLP projection head
    base_lr = float(cfg["training"]["learning_rate"])
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": base_lr * 0.5},
            {"params": model.projection.parameters(), "lr": base_lr * 1.5},
        ],
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * cfg["training"]["warmup_ratio"]),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    ckpt_dir = Path("checkpoints") / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_r5 = -1.0
    history: list[dict] = []

    val_img_indices_np = val_data["img_indices"].numpy()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_total = 0.0
        running_cos = 0.0
        running_nce = 0.0

        for input_ids, attention_mask, img_idx, sample_idx in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            img_embed = train_unique_imgs_gpu[img_idx.to(device, non_blocking=True)]
            en_embed = train_en_cpu[sample_idx].to(device, dtype=torch.float32, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_fp16):
                z_tr = model(input_ids, attention_mask)
                loss_dict = criterion(z_tr, z_en_teacher=en_embed, z_img_teacher=img_embed)

            scaler.scale(loss_dict["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_total += float(loss_dict["total"].item())
            running_cos += float(loss_dict["cosine"].item())
            running_nce += float(loss_dict["infonce"].item())

        val_text_embeds = encode_all_texts(
            model, val_data["input_ids"], val_data["attention_mask"], device, use_fp16=use_fp16
        )
        val_metrics = compute_retrieval_metrics(
            val_text_embeds, val_data["unique_imgs"], text_to_image_index=val_img_indices_np
        )
        ep_sec = time.perf_counter() - ep_start
        n_batches = len(train_loader)
        record = {
            "epoch": epoch,
            "train_loss": round(running_total / n_batches, 5),
            "train_cos_loss": round(running_cos / n_batches, 5),
            "train_nce_loss": round(running_nce / n_batches, 5),
            "val_R@1": round(val_metrics["R@1"], 2),
            "val_R@5": round(val_metrics["R@5"], 2),
            "val_R@10": round(val_metrics["R@10"], 2),
            "val_MRR": round(val_metrics["MRR"], 4),
            "val_MedR": val_metrics["MedR"],
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(record)

        marker = ""
        if val_metrics["R@5"] > best_r5:
            best_r5 = val_metrics["R@5"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "backbone": backbone,
                    "embed_dim": cfg["student"]["embed_dim"],
                    "projection_hidden_dim": cfg["student"]["projection_hidden_dim"],
                    "max_length": max_len,
                    "best_val_metrics": val_metrics,
                    "epoch": epoch,
                },
                ckpt_dir / "best_student.pt",
            )
            marker = " *BEST*"

        print(
            f"Ep {epoch:02d}/{epochs} ({ep_sec:4.1f}s) | "
            f"loss={record['train_loss']:.4f} (cos={record['train_cos_loss']:.4f}, nce={record['train_nce_loss']:.4f}) | "
            f"val R@1={record['val_R@1']:5.2f} R@5={record['val_R@5']:5.2f} R@10={record['val_R@10']:5.2f} MRR={record['val_MRR']:.4f}{marker}",
            flush=True,
        )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if device.startswith("cuda")
        else 0.0
    )
    summary = {
        "exp_name": exp_name,
        "backbone": backbone,
        "params_m": round(n_params / 1e6, 2),
        "best_val_R@5": round(best_r5, 2),
        "peak_vram_mb": peak_vram_mb,
        "history": history,
    }
    (ckpt_dir / "train_history.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Finished {exp_name} | best val R@5={best_r5:.2f}% | peak VRAM={peak_vram_mb} MB")


if __name__ == "__main__":
    main()
