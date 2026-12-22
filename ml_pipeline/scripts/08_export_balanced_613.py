"""Export 613 category-balanced, zero-overlap photos (cats, cars, food, sunset, etc.) for emulator testing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from PIL import Image

CATEGORIES: list[tuple[str, list[str]]] = [
    ("kedi", ["kedi", "yavru kedi"]),
    ("araba_ulasim", ["araba", "otomobil", "motosiklet", "otobüs", "kamyon", "tren"]),
    ("yemek_kahve", ["yemek", "mutfak", "kahve", "restoran", "pizza", "pasta", "ekmek", "masa"]),
    ("gece_gunbatimi", ["gün batımı", "günbatımı", "gece", "köprü", "gökdelen", "ışık"]),
    ("deniz_tekne", ["tekne", "gemi", "yat", "okyanus", "dalga", "sörf", "deniz"]),
    ("kar_dag", ["karlı", "kayak", "snowboard", "kardan", "dağ", "buz"]),
    ("bisiklet_spor", ["bisiklet", "basketbol", "tenis", "yüzme", "kaykay", "voleybol"]),
    ("muzik_enstruman", ["gitar", "piyano", "keman", "davul", "saksafon", "mikrofon", "konser"]),
    ("cicek_doga", ["çiçek", "gül", "orman", "şelale", "bahçe", "yaprak", "ağaç"]),
    ("diger_hayvanlar", ["at ", "atlar", "kuş", "martı", "ördek", "fil", "inek", "koyun", "balık", "keçi"]),
    ("kitap_bilgisayar", ["bilgisayar", "dizüstü", "kitap", "okuyor", "kütüphane", "ofis", "sınıf"]),
    ("kask_futbol_beyzbol", ["kask", "beyzbol", "hokey", "ragbi", "amerikan futbol"]),
]


def img_hash(img: Image.Image) -> str:
    thumb = img.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    return hashlib.md5(thumb.tobytes()).hexdigest()


def save_compact(img: Image.Image, out_path: Path, max_side: int = 640) -> None:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        rgb = rgb.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
    rgb.save(out_path, quality=78, optimize=True)


def main() -> None:
    existing_dir = Path("data/emulator_gallery_1000")
    out_dir = Path("data/emulator_gallery_extra_613")
    if out_dir.exists():
        for old in out_dir.glob("*.jpg"):
            old.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Hash all existing 1,000 test photos to guarantee 0% overlap
    seen_hashes: set[str] = set()
    if existing_dir.exists():
        for p in existing_dir.glob("*.jpg"):
            with Image.open(p) as im:
                seen_hashes.add(img_hash(im))
    print(f"Existing gallery hashes loaded: {len(seen_hashes)}")

    target_total = 613
    per_cat_target = target_total // len(CATEGORIES)  # 51
    extra_remainder = target_total - per_cat_target * len(CATEGORIES)  # 1

    cat_targets = {
        name: per_cat_target + (1 if i < extra_remainder else 0)
        for i, (name, _) in enumerate(CATEGORIES)
    }
    cat_counts = {name: 0 for name, _ in CATEGORIES}

    # Prioritize validation split (completely unseen!), then train split to fill exact quotas
    f30k_val = load_dataset("atasoglu/flickr30k-turkish", split="validation")
    f30k_train = load_dataset("atasoglu/flickr30k-turkish", split="train")

    saved_records: list[dict] = []
    saved_idx = 0

    def try_collect_from_split(ds, split_label: str) -> None:
        nonlocal saved_idx
        for row_idx in range(len(ds)):
            if all(cat_counts[c] >= cat_targets[c] for c in cat_counts):
                return
            row = ds[row_idx]
            joined = " ".join(row["raw_turkish"]).lower()
            # Avoid adding more plain dogs when filling non-dog categories
            is_dog_heavy = "köpek" in joined

            matched_cat = None
            for cat_name, keywords in CATEGORIES:
                if cat_counts[cat_name] >= cat_targets[cat_name]:
                    continue
                if cat_name != "kedi" and is_dog_heavy:
                    continue
                if any(kw in joined for kw in keywords):
                    matched_cat = cat_name
                    break

            if matched_cat is None:
                continue

            im = row["image"]
            h = img_hash(im)
            if h in seen_hashes:
                continue

            seen_hashes.add(h)
            fname = f"ek_{saved_idx:03d}_{matched_cat}.jpg"
            save_compact(im, out_dir / fname)
            cat_counts[matched_cat] += 1
            saved_records.append(
                {
                    "file": fname,
                    "category": matched_cat,
                    "split": split_label,
                    "caption_tr": row["raw_turkish"][0],
                }
            )
            saved_idx += 1

    print("Scanning validation split (unseen)...")
    try_collect_from_split(f30k_val, "validation")
    print("After validation:", cat_counts)

    print("Filling remaining category quotas from train split (strict 0-overlap dedup)...")
    try_collect_from_split(f30k_train, "train")

    total_mb = sum(p.stat().st_size for p in out_dir.glob("*.jpg")) / (1024 * 1024)
    summary = {
        "total_exported": saved_idx,
        "total_mb": round(total_mb, 2),
        "category_counts": cat_counts,
        "from_validation": sum(1 for r in saved_records if r["split"] == "validation"),
        "from_train": sum(1 for r in saved_records if r["split"] == "train"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
