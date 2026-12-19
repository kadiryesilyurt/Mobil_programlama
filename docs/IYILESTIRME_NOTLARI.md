# İyileştirme ve Özgünlük Notları (`docs/IYILESTIRME_NOTLARI.md`)

## 1. Gerçek Kullanıcı Testi Bulgusu: Türkçe Karaktersiz (ASCII) Yazım Problemi & Deasciifier Çözümü

### Gözlemlenen Problem (Emülatör Canlı Testi — 18.12.2026)
- Doğru Türkçe karakterlerle **`"sahilde koşan köpek"`** araması yapıldığında model 224 fotoğraf içinde ilk 5 sıranın tamamında sahildeki köpek fotoğraflarını yüksek güvenle (`%54`, `%48`, `%47`, `%45`, `%45`) buldu.
- Ancak kullanıcı Türkçe karakter kullanmadan **`"sahılde kosan kopek"`** yazdığında sonuç kalitesi belirgin biçimde düştü (voleybol/kayak/spor fotoğrafları öne çıktı).

### Kök Neden (WordPiece Tokenizasyon Etkisi)
- Eğitilen `ytu-ce-cosmos/turkish-small-bert-uncased` modelinin 32.000 kelimelik `vocab.txt` sözlüğünde doğru Türkçe biçimler tek tam token olarak yer alır:
  - `sahilde` (`27125`), `koşan` (`19378`), `köpek` (`6025`).
- Türkçe noktalı/özel harfler eksik yazıldığında (`sahılde`, `kosan`, `kopek`), WordPiece bu kelimeleri sözlükte bulamadığı için anlamı bozan alt parçalara böler (`kop + ##ek` → *"kopmak"* kökü gibi).

### Planlanan Sıfır-Ek-Maliyet Çözüm (Sözlük-Tabanlı Türkçe Deasciifier)
- Uygulamada zaten gömülü olan `assets/models/vocab.txt` açılışta bir kez okunurken, `##` ile başlamayan ve Türkçe karakter (`ç, ğ, ı, ö, ş, ü`) içeren tüm gerçek kelimeler için bir **ASCII iskelet sözlüğü** (`ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u`) oluşturulacak:
  - `kopek` → `köpek`
  - `kosan` → `koşan`
  - `sahilde` / `sahılde` → `sahilde`
  - `cocuk` → `çocuk`, `goruntusu` → `görüntüsü`, `dagda` → `dağda`
- **Güvenlik kuralı (sıfır yanlış düzeltme):** Kullanıcının yazdığı kelime zaten `vocab.txt` içinde tam kelime olarak varsa (`kar`, `son`, `kurt` vb.) dokunulmaz; yalnızca sözlükte tam karşılığı olmayan kelimelerde en yüksek frekanslı (en düşük token ID'li) Türkçe eşleşme uygulanır.
- **Maliyet:** ~0.02 ms/sorgu, **0 MB** ek model boyutu, %100 çevrimdışı.
- **Rapor Değeri (Bölüm 2.1 Özgünlük & 1.1.3 Deneyler):** Gerçek mobil kullanıcı testinden doğan hata analizi + önce/sonra görsel ve metrik kıyaslaması olarak rapora eklenecek.
