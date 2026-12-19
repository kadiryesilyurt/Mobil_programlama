# Sistemin Çalışma Mantığı: Sıfırdan Örneklerle Adım Adım Anlatım

Bu doküman, **Türkçe İstem Kullanarak Galeride Fotoğraf Arama** projesinin hiçbir kod bilgisi gerektirmeden, tamamen somut sayı örnekleriyle baştan sona çalışma mantığını özetler.

---

## 1. "512'lik Vektör" (Embedding) Nedir? (Önce 3 Sayıyla Anla)

Bilgisayar bir fotoğrafı görünce "tatlı köpek" demez; yalnızca milyonlarca renk pikseli görür. Bir cümleyi görünce de anlamını bilmez. İkisini karşılaştırmak için hem fotoğrafı hem yazıyı **ortak bir anlam koordinatına (vektöre)** çeviririz.

Dünyadaki her şeyi **sadece 3 özellikten oluşan 3'lük bir vektörle** tarif ettiğimizi hayal edelim:
- **1. kutu:** *"Köpek / hayvan var mı?"*
- **2. kutu:** *"Deniz / sahil / su var mı?"*
- **3. kutu:** *"Müzik / gitar var mı?"*

Galerideki 3 fotoğraf bu 3 kutuya göre şöyle sayılara dönüşür:
- **Foto A (Sahildeki köpek):** `[0.85,  0.52,  0.00]` *(bol köpek, bol sahil, sıfır gitar)*
- **Foto B (Gitar çalan adam):** `[0.00,  0.05,  0.99]` *(sıfır köpek, sıfır sahil, tam gitar)*
- **Foto C (Evde uyuyan köpek):** `[0.98,  0.00,  0.00]` *(tam köpek, sıfır sahil, sıfır gitar)*

### 3 Kutudan 512 Kutuya Geçiş
Gerçek dünyada sadece köpek, sahil ve gitar yok; kar, bisiklet, yemek, akşam, kırmızı, gülen insan, araba, kedi, ofis, gözlük gibi binlerce kavram vardır.
- İşte **512'lik vektör** (`[0.041, -0.128, 0.309, ..., -0.072]`), yapay zekanın eğitim sırasında kendi kendine öğrendiği **512 soyut anlam koordinatıdır**.
- Bu 512 kutunun adını biz koymayız; yapay zeka milyonlarca fotoğrafa bakarak dünyayı en iyi özetleyen 512 sayısal ekseni kendi keşfeder.
- **L2 Normalizasyonu (Boyunu `1.0` Yapma):** Her vektör, uzunluğu tam `1.0` olacak şekilde ölçeklenir. Böylece büyük sayı / küçük sayı haksızlığı olmaz; iki vektörün **yönü** ne kadar aynıysa anlamları o kadar benzer sayılır.

---

## 2. Göz–Okuyucu ve "Çeviri" Meselesi: Tam Olarak Ne Yaptık?

> **En Kritik Ayrım:** Telefon çalışırken **hiçbir çeviri yapılmaz**. Paralel İngilizce–Türkçe cümleler **sadece PC'de eğitim yaparken ders kitabı** olarak kullanıldı.

Adım adım kronolojik süreç şöyledir:

### 2.1 Apple'ın Hazır Öğretmeni (`MobileCLIP2-S0`)
- Apple bu modeli zaten milyarlarca `(fotoğraf, İngilizce cümle)` çiftiyle eğitmiştir.
- Yani Apple'ın 512'lik haritası **zaten hazır ve sabittir**:
  - Apple'ın **Gözü (Vision Encoder)** sahildeki köpek fotoğrafına bakıp haritada `[0.85, 0.52, 0.00]` noktasını işaretler.
  - Apple'ın **İngilizce Okuyucusu (Text Encoder)** `"a dog running on the beach"` yazısına bakıp aynı bölgeyi `[0.84, 0.54, 0.00]` işaretler.
- **Biz Apple'ın Gözüne hiç dokunmadık!** Yani fotoğrafların haritadaki yerleri baştan sona sabit kaldı.

### 2.2 PC'de (RTX 3060) Ders Çalışması — Eğitim Aşaması
1. Elimizde `Flickr30k-TR` adında **145.000 satırlık bir ders kitabı** vardı. Her satırda 3 bilgi yan yana durur:
   - **Fotoğraf:** *(sahildeki köpek resmi)*
   - **İngilizcesi:** `"A dog running on the beach"`
   - **Türkçesi:** `"Sahilde koşan bir köpek"`
2. **Cevap Anahtarı Çıkarma (Faz 1):** Apple'ın donuk öğretmenine bu fotoğrafları ve İngilizce cümleleri okutup haritadaki hedef koordinatlarını kaydettik:
   - Fotoğraf hedefi $z_{\text{img}}$ = `[0.85, 0.52, 0.00]`
   - İngilizce hedefi $z_{\text{en}}$ = `[0.84, 0.54, 0.00]`
3. **Türkçe Öğrenciyi Eğitme (Faz 2):** Yıldız Teknik Üniversitesi'nin önceden Türkçe metinlerle eğittiği **`turkish-small-bert-uncased`** modelini aldık. Bu model zaten **Türkçe'yi anlar** (`sahil ≈ kumsal`, `koşmak ≈ zıplamak`), ancak **Apple'ın 512'lik haritasını bilmez**.
4. Öğrenciye **sadece Türkçe cümleyi** verdik (`"Sahilde koşan bir köpek"`):
   - İlk turda rastgele bir koordinat üretti (`[-0.30, 0.12, 0.71]`).
   - Cevap anahtarına bakıp *"Hayır, `[0.84, 0.54, 0.00]` noktasına gitmen gerekiyordu!"* diyerek ağırlıklarını güncelledik.
5. 145.000 Türkçe cümleyle 12 tur (epoch) eğitim sonunda Türkçe Öğrenci, **İngilizce'ye hiç uğramadan doğrudan Türkçe cümleden Apple'ın haritasındaki doğru koordinatı üretmeyi** öğrendi.
6. **Genelleme Gücü:** Türkçe BERT zaten Türkçe kelime akrabalıklarını bildiği için eğitimde hiç görmediği `"kumsalda oynayan yavru köpek"` cümlesini bile haritanın **sahil + köpek** bölgesine indirir.

### 2.3 Eğitim Bitince Telefona Ne Gidiyor?
- Apple'ın İngilizce Okuyucusu → **Atıldı, telefona gitmedi.**
- 145.000 cümlelik ders kitabı → **PC'de kaldı, telefona gitmedi.**
- Telefona sadece **2 parça** girer:
  1. **Apple'ın Gözü (`mobileclip2_s0_visual_int8.onnx`):** Fotoğrafı 512'lik haritaya koyar.
  2. **Bizim Türkçe Öğrencimiz (`turkish_text_encoder_fp16.onnx`):** Türkçe yazıyı **aynı** 512'lik haritaya koyar.

---

## 3. "Yanlışlardan Uzaklaştırma" (`InfoNCE`) Mantığı Nedir?

Eğitimde öğrenciye **sadece "doğru cevaba yakın ol"** (`MSE + Cosine`) dersek iki sinsi problem oluşur:

1. **Ortalamaya Kaçıp Bulanıklaşma (*Tembel Öğrenci Sorunu*):**
   - Veri setinde dışarıda yürüyen insanlarla ilgili yüzlerce benzer fotoğraf vardır (*"parkta yürüyen adam"*, *"sokakta yürüyen kadın"*, *"köpekle yürüyen çocuk"*).
   - Öğrenci sadece ortalama hatasını düşürmeye çalışırsa, risk almamak için hepsini **"dışarıdaki insan" bölgesinin ortasına** yığar.
   - Sonuçta arama yaptığında doğru fotoğraf `%48`, alakasız başka bir dış mekan fotoğrafı da `%46` alır; **hangisinin 1. sıra olduğu bulanıklaşır**.

2. **Fotoğraf ile Yazı Arasındaki Boşluk (*Modality Gap*):**
   - Apple'ın kendi modelinde bile bir fotoğrafın vektörü ($z_{\text{img}}$) ile İngilizce yazısının vektörü ($z_{\text{en}}$) tıpatıp üst üste binmez.
   - Öğrenciyi sadece İngilizce yazıya benzetirsek, öğrenci *"Benim ürettiğim Türkçe vektör gerçekten 255 yanlış fotoğrafı eleyip doğru fotoğrafı 1. sıraya çıkarabiliyor mu?"* sınavından hiç geçmemiş olur.

### Çözüm: `InfoNCE` (256 Şıklı Çoktan Seçmeli Sınav)
Eğitimde her adımda (batch) masaya **256 fotoğraf** ve **256 Türkçe cümle** koyuyoruz:
- *"1. cümleyi (`'sahilde koşan köpek'`) masadaki **256 fotoğrafın HEPSİYLE** çarp! 1. fotoğrafın skoru (doğru şık) tavana çıksın, geri kalan **255 yanlış fotoğrafın** skorları ise **dibe insin**!"*

| Kayıp Bileşeni | Görevi | Benzetme |
| :--- | :--- | :--- |
| **`MSE + Cosine`** | Türkçe vektörü İngilizce öğretmenin koordinatına yaklaştırır | Öğrenciyi hızla **doğru mahalleye** götürür |
| **`Symmetric InfoNCE`** | Doğru fotoğrafı çeker, aynı batch'teki 255 yanlış fotoğrafı iter | O mahallede **doğru evi diğer 255 evden bıçak gibi ayırt ettirir** |

**Gerçek Deney Kanıtı (`07_pc_demo.py`):** `"karlı dağda kayak"` aramasında 3 doğru karlı fotoğraf **`%44.8 / %44.4 / %42.1`** alırken, 4. sıradaki yanlış fotoğraf bir anda **`%7.2`**'ye düşer. Bu keskin uçurumu yaratan şey **`InfoNCE`**'dir.

---

## 4. Sahne 1 — Ön-İndeksleme (Aramadan ÖNCE, 1 Kez Yapılır)

"Galeriyi İndeksle" butonuna bastığında telefonundaki her fotoğraf için (ör. 12 Ağustos 2025'te `Camera` albümünde çekilmiş sahildeki köpek fotoğrafı `IMG_001.jpg`) şu 4 adım çalışır:

1. **Hazırlık (`ImagePreprocessor`):** 12 megapiksellik fotoğraf küçültülüp tam **256×256 kare** yapılır; her pikselin R, G, B değeri `0..255` yerine `0.0..1.0` arasına bölünür.
2. **Gözden Geçirme (`Vision ONNX`):** 256×256 piksel matrisi `MobileCLIP2-S0` gözünden geçer → fotoğrafın **512 sayılık kimlik kartı (vektörü)** çıkar.
3. **EXIF Kimliği Çıkarma:** Çekim tarihinden (`12.08.2025`) ve albümünden (`Camera`) Türkçe aranabilir metin üretilir: `"camera kamera fotoğraf 2025 ağustos yaz"`.
4. **Yerel Veritabanına (SQLite) Kayıt:**
   - Dosya yolu, tarih ve albüm kaydedilir (`indexed_photos`).
   - **512 sayılık vektör** kaydedilir (`photo_embeddings` — 512 sayı × 4 bayt = **2 KB**; yani 10.000 fotoğraf sadece **~20 MB**!).
   - Türkçe metadata metni **FTS4** tam metin tablosuna yazılır (`photo_metadata_fts`).

> İndeksleme bitince Göz (`Vision ONNX`) modeli kapatılır. Arama sırasında **fotoğrafların piksellerine bir daha hiç bakılmaz**; sadece 2 KB'lık 512 sayılık vektörler kullanılır.

---

## 5. Sahne 2 — Metin Yazıp Fotoğrafı Bulana Kadar Geçen 6 Adım (~15 ms!)

Örnek sorgu: **`"2025 sahilde koşan köpek"`**

### Adım 1 — Sorguyu Parçalama (`TurkishQueryParser`)
- `"2025"` → Yıl filtresi yakalanır (`01.01.2025 – 31.12.2025`).
- Kalan görsel tarif: **`"sahilde koşan köpek"`**.

### Adım 2 — Kelimeleri Sayıya Çevirme (`WordPiece Tokenizer`)
Yapay zeka harfleri değil, sözlük numaralarını (**Token ID**) okur:
1. Türkçe kuralla küçük harfe çevrilir (`İ → i`, `I → ı`).
2. 32.000 kelimelik `vocab.txt` sözlüğünden Token ID'lere çevrilir (sözlükte olmayan ekli kelimeler kök + `##ek` şeklinde bölünür):
   - `[CLS]` = `2`, `sahilde` = `27125`, `koşan` = `19378`, `köpek` = `6025`, `[SEP]` = `3`, kalan 59 kutu `0` (`[PAD]`).
3. Yanına **`attention_mask`** eklenir: `[1, 1, 1, 1, 1, 0, 0, ..., 0]` (*"İlk 5 kutu gerçek kelime, kalan 59 kutu boşluk; dikkate alma!"*).

### Adım 3 — Türkçe Okuyucudan Geçirme (`Text ONNX` — ~12–20 ms)
- 64 sayılık `input_ids` ve `attention_mask`, `turkish_text_encoder_fp16.onnx` modeline girer.
- Çıktı: Sorgunun **512 sayılık anlam vektörü** $q$ (3'lük örneğimizde **`[0.83, 0.55, 0.01]`**).
- *(Bu aşamada ML Kit yok, internet yok, çeviri yok!)*

### Adım 4 — Tüm Galeriyle Kosinüs Benzerliği (Nokta Çarpım — ~1 ms)
Sorgu vektörü $q$, RAM'deki tüm fotoğraf vektörleriyle kutu kutu çarpılıp toplanır:

- **Foto A (2025, Sahilde köpek `[0.85, 0.52, 0.00]`):**
  $$0.83 \times 0.85 + 0.55 \times 0.52 + 0.01 \times 0.00 = \mathbf{0.99}$$
- **Foto C (2023, Evde köpek `[0.98, 0.00, 0.00]`):**
  $$0.83 \times 0.98 + 0.55 \times 0.00 + 0.01 \times 0.00 = \mathbf{0.81}$$
- **Foto B (2025, Gitar çalan adam `[0.00, 0.05, 0.99]`):**
  $$0.83 \times 0.00 + 0.55 \times 0.05 + 0.01 \times 0.99 = \mathbf{0.04}$$

### Adım 5 — Hibrit Skor Birleştirme (`Semantik + FTS4 + EXIF`)
Sorguda tarih/albüm ipucu (`"2025"`) varsa ağırlıklı hibrit skor hesaplanır:

$$\text{Toplam Skor} = 0.80 \cdot s_{\text{Kosinüs}} + 0.12 \cdot s_{\text{FTS4}} + 0.08 \cdot s_{\text{EXIF}}$$

- **Foto A (2025, sahilde köpek):** $0.80(0.99) + 0.12(1.0) + 0.08(1.0) = \mathbf{0.992}$ → **1. SIRA**
- **Foto C (2023, evde köpek):** $0.80(0.81) + 0.12(0) + 0.08(0) = \mathbf{0.648}$ → **2. SIRA**
- **Foto B (2025, gitar):** $0.80(0.04) + 0.12(1.0) + 0.08(1.0) = \mathbf{0.232}$ → **EN ALTA** *(2025 olsa bile köpek/sahil olmadığı için öne geçemez!)*

*(Sorguda tarih/albüm ipucu yoksa saf Kosinüs Benzerliği kullanılır.)*

### Adım 6 — Sırala ve Ekranda Göster
Skorlar büyükten küçüğe sıralanır, en alakalı fotoğraflar köşelerinde `%` benzerlik rozetiyle galeri ızgarasında gösterilir.

---

## 6. Tek Satırda Büyük Resim

- **Ön-İndeksleme (1 kez):** `Fotoğraf → 256×256 → Göz ONNX → 512 sayı + EXIF → SQLite (BLOB + FTS4)`
- **Arama (~15 ms, ML Kit YOK):** `Türkçe yazı → Tarih/Albüm ayır → WordPiece (64 ID) → Türkçe Okuyucu ONNX → 512 sayı → Galeri vektörleriyle nokta çarpım → Hibrit skor → Sırala`
