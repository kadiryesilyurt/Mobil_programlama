# Mimari Tasarım: Türkçe İstem Kullanarak Galeride Fotoğraf Arama

Bu doküman, KTÜ Bilgisayar Mühendisliği Mobil Programlama dönem projesi (`Proje_Mobil_26.pdf`) için oluşturulan iki ayaklı sistem mimarisini tanımlar:

1. **`ml_pipeline/` (PC + CUDA RTX 3060 6 GB):** Dondurulmuş `MobileCLIP2-S0` görsel/metin öğretmeninden faydalanarak hafif bir **Türkçe Metin Kodlayıcı (`ytu-ce-cosmos/turkish-small-bert-uncased` + 512d projeksiyon)** damıtır, değerlendirir (`Recall@1/@5/@10`, `MRR`) ve INT8 nicelenmiş `.onnx` modellerini üretir.
2. **`mobile_app/` (Flutter + Dart — Android):** %100 çevrimdışı çalışan, fotoğrafları arka planda artımlı olarak ön-indeksleyen (vektör + EXIF/SQLite FTS5) ve arama anında **ML Kit veya çeviri modeli kullanmadan** Türkçe doğal dil sorgularını milisaniyeler içinde sıralayan mobil uygulama.

## Özgünlük Kriterlerine Uyum (`Proje_Mobil_26.pdf` Bölüm 2.1)

- **(a) Ön-İndeksleme:** Galeri fotoğrafları arka planda (`Dart Isolate` + `MobileCLIP2-S0 Vision ONNX`) tek seferlik işlenip 512-boyutlu L2-normalize embedding vektörü + EXIF metadata + SQLite FTS5 indeksi olarak saklanır.
- **(b) Arama Anında ML Kit Yok:** Arama sırasında yalnızca yerel damıtılmış Türkçe metin kodlayıcı (`turkish_text_encoder_int8.onnx`) sorguyu vektöre çevirir ve önceden indekslenmiş vektör matrisi + FTS5 indeksi üzerinde hibrit skorlama yapılır.

## Bileşen Akışı

```text
[PC / CUDA RTX 3060]
TasvirEt / MS-COCO-TR
  ├─► MobileCLIP2-S0 (Teacher) ─► Ön-hesaplanmış Embedding Önbelleği (.npy)
  └─► Turkish Small-BERT + Projection (Student, FP16) ─► INT8 ONNX Export
                                                            │
      ┌─────────────────────────────────────────────────────┘
      ▼
[Android / Flutter - %100 Çevrimdışı]
  ├── Ön-İndeksleme: MediaStore + EXIF ─► Vision ONNX ─► SQLite (BLOB Vektör + FTS5)
  └── Arama: Türkçe İstem ─► QueryParser + WordPiece ─► Text ONNX ─► Kosinüs + FTS5 Hibrit Sıralama
```

## Klasör Yapısı

- `ml_pipeline/`: PyTorch CUDA eğitim, değerlendirme ve ONNX/INT8 export hattı
- `mobile_app/`: Clean Architecture + MVVM Flutter mobil uygulama iskeleti
- `docs/`: KTÜ Ön Raporu, UML diyagramları ve deney çıktı dosyaları
