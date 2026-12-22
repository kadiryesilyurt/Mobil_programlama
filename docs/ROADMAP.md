# Uygulama Yol Haritası ve Faz Takibi

| Faz | Başlık | Durum | Ana Çıktı |
| :--- | :--- | :--- | :--- |
| **Faz 0** | Ortam Doğrulama & Flutter Android Kurulumu | ✅ Tamamlandı | CUDA + Python bağımlılıkları, `mobile_app/android/` |
| **Faz 1** | Veri Seti Hazırlığı & Öğretmen Embedding Önbelleği | ✅ Tamamlandı | `01_prepare_datasets.py`, `train/val/test` `.npy` önbellek |
| **Faz 2** | CUDA Türkçe Metin Kodlayıcı Damıtma & Ablasyon | ✅ Tamamlandı | `best_student.pt`, `04_evaluate_retrieval.py`, `ml_eval.json` |
| **Faz 3** | ONNX Export, INT8 Kuantizasyon & Parite Testi | ✅ Tamamlandı | `mobile_app/assets/models/*.onnx`, `06_verify_onnx_parity.py` |
| **Faz 4** | Mobil Çekirdek: Ön-İndeksleme & Hibrit Arama | ✅ Tamamlandı | SQLite/FTS4, Isolate ONNX motoru, MediaStore + birim testleri |
| **Faz 5** | Flutter UI/UX & Android Benchmark Ekranı | ✅ Tamamlandı | Çalışan çevrimdışı Android APK + Deasciifier + 1.708 foto benchmark |
| **Faz 6** | KTÜ Akademik Raporu *(EN SON ADIM)* | ✅ Tamamlandı | `docs/KTU_Mobil_Programlama_On_Raporu.docx` & `.pdf` |
