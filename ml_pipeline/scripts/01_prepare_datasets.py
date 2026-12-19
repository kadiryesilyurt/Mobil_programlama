"""Stage 1: Download & prepare Turkish vision-language splits with zero train/test leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm


def image_fingerprint(img: Image.Image) -> str:
    """Fast perceptual-like exact thumbnail hash to detect Flickr8k/Flickr30k overlap."""
    thumb = img.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    return hashlib.md5(thumb.tobytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_flickr30k_split(
    ds,
    dataset_name: str,
    split_name: str,
    compute_hashes: bool = False,
) -> tuple[list[dict], list[dict], set[str]]:
    images_meta: list[dict] = []
    pairs: list[dict] = []
    hashes: set[str] = set()

    for img_idx, row in enumerate(tqdm(ds, desc=f"Prepare {dataset_name}[{split_name}]")):
        if compute_hashes:
            hashes.add(image_fingerprint(row["image"]))

        images_meta.append(
            {
                "img_idx": img_idx,
                "hf_dataset": dataset_name,
                "hf_split": split_name,
                "row_idx": img_idx,
                "imgid": int(row["imgid"]),
            }
        )

        en_list = [s["raw"].strip() for s in row["sentences"]]
        tr_list = [t.strip() for t in row["raw_turkish"]]
        n_caps = min(len(en_list), len(tr_list))
        for cap_i in range(n_caps):
            if tr_list[cap_i] and en_list[cap_i]:
                pairs.append(
                    {
                        "img_idx": img_idx,
                        "caption_tr": tr_list[cap_i],
                        "caption_en": en_list[cap_i],
                        "source": "flickr30k_tr",
                    }
                )

    return images_meta, pairs, hashes


def prepare_tasviret_test(
    ds,
    dataset_name: str,
    train_hashes: set[str],
) -> tuple[list[dict], list[dict], int]:
    images_meta: list[dict] = []
    pairs: list[dict] = []
    skipped_overlap = 0
    next_img_idx = 0

    for row_idx, row in enumerate(tqdm(ds, desc=f"Prepare {dataset_name}[test] (dedup)")):
        fp = image_fingerprint(row["image"])
        if fp in train_hashes:
            skipped_overlap += 1
            continue

        img_idx = next_img_idx
        next_img_idx += 1
        images_meta.append(
            {
                "img_idx": img_idx,
                "hf_dataset": dataset_name,
                "hf_split": "test",
                "row_idx": row_idx,
                "imgid": int(row["imgid"]),
            }
        )

        for key in ("caption0", "caption1"):
            cap = (row.get(key) or "").strip()
            if cap:
                pairs.append(
                    {
                        "img_idx": img_idx,
                        "caption_tr": cap,
                        "caption_en": "",
                        "source": "tasviret_human_tr",
                    }
                )

    return images_meta, pairs, skipped_overlap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    f30k_name = cfg["datasets"]["flickr30k_tr"]
    tasviret_name = cfg["datasets"]["tasviret_tr"]
    out_dir = Path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading / loading {f30k_name} ...")
    f30k = load_dataset(f30k_name)

    train_imgs, train_pairs, train_hashes = prepare_flickr30k_split(
        f30k["train"], f30k_name, "train", compute_hashes=True
    )
    val_imgs, val_pairs, _ = prepare_flickr30k_split(
        f30k["validation"], f30k_name, "validation", compute_hashes=False
    )
    test_f30k_imgs, test_f30k_pairs, _ = prepare_flickr30k_split(
        f30k["test"], f30k_name, "test", compute_hashes=False
    )

    print(f"Downloading / loading {tasviret_name} [test] ...")
    tasviret_test = load_dataset(tasviret_name, split="test")
    tasviret_imgs, tasviret_pairs, skipped = prepare_tasviret_test(
        tasviret_test, tasviret_name, train_hashes
    )

    splits_to_save = {
        "train": (train_imgs, train_pairs),
        "val": (val_imgs, val_pairs),
        "test_f30k": (test_f30k_imgs, test_f30k_pairs),
        "test_tasviret": (tasviret_imgs, tasviret_pairs),
    }

    summary = {"tasviret_overlap_removed": skipped, "splits": {}}
    for name, (imgs, pairs) in splits_to_save.items():
        write_jsonl(out_dir / f"{name}_images.jsonl", imgs)
        write_jsonl(out_dir / f"{name}_pairs.jsonl", pairs)
        summary["splits"][name] = {
            "unique_images": len(imgs),
            "caption_pairs": len(pairs),
        }

    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Dataset preparation complete:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
