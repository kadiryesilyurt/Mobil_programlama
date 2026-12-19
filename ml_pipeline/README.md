# ML Pipeline — CUDA Cross-Modal Distillation & ONNX Export

Bu modül, NVIDIA RTX 3060 (6 GB VRAM) üzerinde dondurulmuş **MobileCLIP2-S0** öğretmen modelini kullanarak hafif bir **Türkçe Metin Kodlayıcı** damıtır, değerlendirir ve Flutter uygulaması için INT8 nicelenmiş `.onnx` dosyalarını üretir.

## Kurulum

```powershell
cd ml_pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Not: PyTorch'un CUDA sürümü sisteminizde kurulu değilse kendi CUDA sürümünüze uygun PyTorch tekerleğini (ör. `cu124`) kurun.

## Çalıştırma Sırası

1. **Veri Seti Hazırlığı:** `TasvirEt (Flickr8k-TR)` ve/veya paralel EN-TR `MS-COCO-TR` çiftlerini `data/processed/` altına JSONL formatında hazırlayın (`image_path`, `caption_en`, `caption_tr`).
2. **Öğretmen Embedding Önbellekleme (6 GB VRAM dostu):**
   ```powershell
   python scripts/02_extract_teacher.py --config configs/distill_mobileclip2_tr.yaml
   ```
3. **Öğrenci Türkçe Metin Kodlayıcı Eğitimi (FP16):**
   ```powershell
   python scripts/03_train_student_tr.py --config configs/distill_mobileclip2_tr.yaml
   ```
4. **ONNX Export + INT8 Kuantizasyon (Flutter varlıklarına kopyalar):**
   ```powershell
   python scripts/05_export_onnx.py --config configs/distill_mobileclip2_tr.yaml
   ```
