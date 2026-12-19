# Mobile App — Türkçe İstemle Çevrimdışı Galeri Arama (Flutter)

%100 cihaz içi (çevrimdışı) çalışan Flutter/Android uygulaması.

## Önemli Mimari Özellikler

- **Ön-İndeksleme:** Galeri fotoğrafları arka planda (`Dart Isolate`) artımlı olarak taranır; `MobileCLIP2-S0` Vision ONNX modeli ile 512-boyutlu embedding vektörü ve EXIF metadata çıkarılıp SQLite + FTS5 tablosuna kaydedilir.
- **ML Kit'siz Arama:** Arama anında ML Kit veya harici çeviri servisi kullanılmaz. Damıtılmış Türkçe metin kodlayıcı (`turkish_text_encoder_int8.onnx`) doğrudan Türkçe istemi vektöre çevirir; Kosinüs Benzerliği + FTS5/EXIF hibrit skorlamayla sonuçlar milisaniyeler içinde sıralanır.

## Android Platform Dosyalarını Oluşturma ve Çalıştırma

İlk kurulumda `mobile_app/` klasörü içinde Android platform klasörünü ve bağımlılıkları oluşturmak için:

```powershell
cd mobile_app
flutter create --platforms=android --org com.ktu.mobil .
flutter pub get
```

Ardından `ml_pipeline/scripts/05_export_onnx.py` çıktılarının (`mobileclip2_s0_visual_int8.onnx`, `turkish_text_encoder_int8.onnx`, `vocab.txt`, `model_manifest.json`) `assets/models/` altında bulunduğunu doğrulayıp çalıştırın:

```powershell
flutter run
```
