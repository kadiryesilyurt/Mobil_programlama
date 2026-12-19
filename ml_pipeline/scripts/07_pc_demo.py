"""PC Verification & Interactive Demo using the EXACT exported mobile ONNX models."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw


def tr_lower(text: str) -> str:
    return text.translate(
        str.maketrans(
            {"İ": "i", "I": "ı", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü"}
        )
    ).lower()


def load_vocab(vocab_path: Path) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for idx, line in enumerate(vocab_path.read_text(encoding="utf-8").splitlines()):
        tok = line.strip()
        if tok:
            vocab[tok] = idx
    return vocab


def wordpiece_encode(
    text: str, vocab: dict[str, int], max_len: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Python mirror of Flutter's TurkishWordPieceTokenizer (no transformers needed)."""
    import re

    norm = re.sub(r"\s+", " ", tr_lower(text).strip())
    spaced = re.sub(r"([^\w\sçğıöşü])", r" \1 ", norm)
    words = [w for w in spaced.split() if w]

    cls_id = vocab.get("[CLS]", 2)
    sep_id = vocab.get("[SEP]", 3)
    unk_id = vocab.get("[UNK]", 1)
    pad_id = vocab.get("[PAD]", 0)

    ids = [cls_id]
    for word in words:
        start = 0
        word_ids: list[int] = []
        failed = False
        while start < len(word):
            end = len(word)
            matched = None
            while start < end:
                sub = word[start:end] if start == 0 else "##" + word[start:end]
                if sub in vocab:
                    matched = vocab[sub]
                    break
                end -= 1
            if matched is None:
                failed = True
                break
            word_ids.append(matched)
            start = end
        for tid in ([unk_id] if failed else word_ids):
            if len(ids) >= max_len - 1:
                break
            ids.append(tid)
        if len(ids) >= max_len - 1:
            break
    ids.append(sep_id)

    input_ids = np.full((1, max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((1, max_len), dtype=np.int64)
    input_ids[0, : len(ids)] = ids
    attention_mask[0, : len(ids)] = 1
    return input_ids, attention_mask


def preprocess_image(path: Path, size: int = 256) -> np.ndarray:
    """Exact mirror of Flutter's preprocessImageBytesToChw (center-crop 256x256, [0,1] CHW)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((nw, nh), Image.Resampling.BILINEAR)
    left = (nw - size) // 2
    top = (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 256, 256]


def save_result_grid(
    query: str,
    matches: list[tuple[Path, float]],
    out_path: Path,
) -> None:
    tile = 220
    pad = 12
    header = 44
    cols = len(matches)
    canvas = Image.new("RGB", (cols * (tile + pad) + pad, tile + header + 32), (24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), f"Sorgu: {query}", fill=(240, 244, 255))

    for i, (img_path, score) in enumerate(matches):
        im = Image.open(img_path).convert("RGB")
        im.thumbnail((tile, tile))
        x = pad + i * (tile + pad)
        y = header
        canvas.paste(im, (x, y))
        draw.text((x, y + tile + 4), f"#{i+1}  %{score*100:.1f}  {img_path.name[:16]}", fill=(180, 220, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="PC uzerinde mobil ONNX Turkce galeri arama testi")
    parser.add_argument("--models-dir", type=Path, default=Path("../mobile_app/assets/models"))
    parser.add_argument("--photos-dir", type=Path, default=Path("data/demo_gallery"))
    parser.add_argument("--query", type=str, nargs="*", default=None, help="Bir veya daha fazla Turkce sorgu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--save-grid", type=Path, default=None, help="Ilk sorgunun sonuclarini PNG olarak kaydet")
    parser.add_argument("--show", action="store_true", help="Her sorguda bulunan ilk 5 fotografi pencerede ac")
    parser.add_argument("--interactive", action="store_true", help="Etkilesimli Turkce arama modu")
    args = parser.parse_args()

    manifest = json.loads((args.models_dir / "model_manifest.json").read_text(encoding="utf-8"))
    vocab = load_vocab(args.models_dir / manifest["vocab_file"])
    img_size = int(manifest["vision_preprocess"]["image_size"])
    max_len = int(manifest["max_text_length"])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    vis_sess = ort.InferenceSession(
        str(args.models_dir / manifest["vision_model"]),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    txt_sess = ort.InferenceSession(
        str(args.models_dir / manifest["text_model"]),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    photo_paths = sorted(
        [p for p in args.photos_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    )
    if not photo_paths:
        raise SystemExit(f"Foto bulunamadi: {args.photos_dir.resolve()}")

    # Faz A: On-Indeksleme (Vision ONNX)
    t0 = time.perf_counter()
    img_vecs = []
    for p in photo_paths:
        tensor = preprocess_image(p, img_size)
        vec = vis_sess.run(None, {"pixel_values": tensor})[0][0]
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        img_vecs.append(vec)
    index_matrix = np.stack(img_vecs, axis=0)  # [N, 512]
    idx_sec = time.perf_counter() - t0
    print(
        f"[ON-INDEKSLEME] {len(photo_paths)} fotograf {idx_sec:.2f} sn'de indekslendi "
        f"({len(photo_paths)/idx_sec:.1f} foto/sn, vektor matrisi={index_matrix.shape})"
    )

    def run_query(q: str, save_path: Path | None = None) -> None:
        qs = time.perf_counter()
        ids, mask = wordpiece_encode(q, vocab, max_len)
        t_tok = (time.perf_counter() - qs) * 1000.0

        t1 = time.perf_counter()
        q_vec = txt_sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
        q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-12)
        t_onnx = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        scores = index_matrix @ q_vec
        order = np.argsort(-scores)[: args.top_k]
        t_rank = (time.perf_counter() - t2) * 1000.0

        print(
            f"\nSorgu: \"{q}\" | Toplam={t_tok+t_onnx+t_rank:.2f} ms "
            f"(Tokenize={t_tok:.2f} ms, ONNX={t_onnx:.2f} ms, Vektor={t_rank:.2f} ms)"
        )
        matches = []
        for rank, i in enumerate(order, 1):
            print(f"  #{rank}  cos={scores[i]:.4f} (%{max(0.0, scores[i])*100:4.1f})  ->  {photo_paths[i].name}")
            matches.append((photo_paths[i], float(scores[i])))

        if save_path is not None:
            save_result_grid(q, matches, save_path)
            print(f"  Gorsel sonuc izgarasi kaydedildi -> {save_path.resolve()}")
            if args.show and hasattr(os, "startfile"):
                os.startfile(str(save_path.resolve()))

    if not args.interactive:
        queries = args.query or ["sahilde koşan köpek", "gitar çalan adam", "karlı dağda kayak", "bisiklet süren çocuk"]
        for idx, q in enumerate(queries):
            out_img = args.save_grid if idx == 0 else None
            if out_img is None and args.show and idx == 0:
                out_img = Path("../docs/benchmarks/pc_last_query.png")
            run_query(q, save_path=out_img)
    else:
        print("\nEtkilesimli mod hazir! (Cikmak icin bos Enter'a bas)")
        last_grid = Path("../docs/benchmarks/pc_last_query.png")
        while True:
            q = input("\nTurkce istem > ").strip()
            if not q:
                break
            run_query(q, save_path=last_grid if args.show else None)


if __name__ == "__main__":
    main()
