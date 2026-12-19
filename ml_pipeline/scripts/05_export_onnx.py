"""Stage 5: Export MobileCLIP2-S0 Vision & Distilled Turkish Text Encoder to INT8 ONNX."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.model import TurkishTextStudent


class VisualExportWrapper(nn.Module):
    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        self.clip_model = clip_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.clip_model.encode_image(pixel_values), p=2, dim=-1)


def extract_preprocess_info(preprocess) -> dict:
    info = {
        "image_size": 256,
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "interpolation": "bilinear",
    }
    transforms = getattr(preprocess, "transforms", [])
    for t in transforms:
        name = t.__class__.__name__
        if name == "Resize":
            size = getattr(t, "size", 256)
            info["image_size"] = size[0] if isinstance(size, (list, tuple)) else int(size)
            interp = getattr(t, "interpolation", None)
            if interp is not None:
                info["interpolation"] = str(interp).split(".")[-1].lower()
        elif name == "CenterCrop":
            size = getattr(t, "size", 256)
            info["image_size"] = size[0] if isinstance(size, (list, tuple)) else int(size)
        elif name == "Normalize":
            info["mean"] = [float(x) for x in t.mean]
            info["std"] = [float(x) for x in t.std]
    return info


def try_reparameterize(model: nn.Module) -> bool:
    try:
        from timm.utils.model import reparameterize_model

        reparameterize_model(model, inplace=True)
        return True
    except Exception:
        return False


def compress_weights_fp16(input_onnx: Path, output_onnx: Path, min_elements: int = 1024) -> None:
    """Store large FP32 initializers as FP16 with Cast(->FP32) for ~2x size reduction & 0.99999 parity."""
    model = onnx.load(str(input_onnx))
    graph = model.graph

    new_initializers = []
    cast_nodes = []
    converted_names: set[str] = set()

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elements:
                fp16_name = f"{init.name}__fp16"
                fp16_arr = arr.astype(np.float16)
                new_initializers.append(numpy_helper.from_array(fp16_arr, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"Cast_{init.name}",
                    )
                )
                converted_names.add(init.name)
                continue
        new_initializers.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_initializers)

    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes + existing_nodes)

    onnx.save(model, str(output_onnx))
    print(f"Weight-only FP16 converted {len(converted_names)} tensors -> {output_onnx.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ckpt_path = args.checkpoint or (Path(cfg["paths"]["checkpoint_dir"]) / "best_student.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {ckpt_path}")

    export_dir = Path(cfg["paths"]["mobile_export_dir"])
    export_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_path.parent / "onnx_fp32"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1) MobileCLIP2-S0 Vision Encoder -> FP32 ONNX -> INT8 Dynamic ONNX
    print("Loading MobileCLIP2-S0 Vision Encoder...")
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["teacher"]["arch"], pretrained=cfg["teacher"]["pretrained"]
    )
    clip_model.eval().cpu()
    reparam_ok = try_reparameterize(clip_model.visual)
    print(f"Vision reparameterize_model applied: {reparam_ok}")

    prep_info = extract_preprocess_info(preprocess)
    img_size = prep_info["image_size"]
    print(f"Vision preprocess config: {prep_info}")

    vision_fp32 = tmp_dir / "mobileclip2_s0_visual_fp32.onnx"
    vision_int8 = export_dir / "mobileclip2_s0_visual_int8.onnx"

    print("Exporting Vision Encoder to FP32 ONNX...")
    torch.onnx.export(
        VisualExportWrapper(clip_model),
        torch.randn(1, 3, img_size, img_size),
        str(vision_fp32),
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print("Quantizing Vision Encoder (selective MatMul/Gemm QInt8 per-channel; Conv kept FP32)...")
    quantize_dynamic(
        str(vision_fp32),
        str(vision_int8),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    # 2) Distilled Turkish Text Student -> FP32 ONNX -> INT8 Dynamic ONNX
    print(f"Loading Turkish student checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    backbone = ckpt["backbone"]
    max_len = int(ckpt["max_length"])

    student = TurkishTextStudent(
        backbone_name=backbone,
        embed_dim=int(ckpt["embed_dim"]),
        projection_hidden_dim=int(ckpt["projection_hidden_dim"]),
        dropout=0.0,
    ).eval().cpu()
    student.load_state_dict(ckpt["state_dict"])

    text_fp32 = tmp_dir / "turkish_text_encoder_fp32.onnx"
    text_out = export_dir / "turkish_text_encoder_fp16.onnx"

    print("Exporting Turkish Text Encoder to FP32 ONNX...")
    torch.onnx.export(
        student,
        (
            torch.ones(1, max_len, dtype=torch.long),
            torch.ones(1, max_len, dtype=torch.long),
        ),
        str(text_fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["text_embeds"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "text_embeds": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    print("Compressing Turkish Text Encoder (weight-only FP16 for >=0.9999 parity & universal Android CPU support)...")
    compress_weights_fp16(text_fp32, text_out)

    # Remove stale int8 text model if present so assets/models/ stays clean
    stale_int8 = export_dir / "turkish_text_encoder_int8.onnx"
    if stale_int8.exists():
        stale_int8.unlink()

    # 3) Copy vocab.txt and write model_manifest.json
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    vocab_saved = tokenizer.save_vocabulary(str(tmp_dir))
    if not vocab_saved:
        raise RuntimeError("vocab.txt kaydedilemedi.")
    shutil.copy2(vocab_saved[0], export_dir / "vocab.txt")

    vision_mb = round(vision_int8.stat().st_size / (1024 * 1024), 2)
    text_mb = round(text_out.stat().st_size / (1024 * 1024), 2)
    manifest = {
        "model_version": cfg["project"]["model_version"],
        "embed_dim": int(ckpt["embed_dim"]),
        "max_text_length": max_len,
        "vision_model": vision_int8.name,
        "vision_size_mb": vision_mb,
        "text_model": text_out.name,
        "text_size_mb": text_mb,
        "total_size_mb": round(vision_mb + text_mb, 2),
        "vocab_file": "vocab.txt",
        "student_backbone": backbone,
        "vision_preprocess": prep_info,
    }
    (export_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nONNX export complete:")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
