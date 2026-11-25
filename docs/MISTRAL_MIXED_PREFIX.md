# Mistral-7B: blok bazlı 4/6-bit seçim deneyi

**Ölçümden önce sabitlenen protokol, 25 Kasım 2026.** Mevcut Mistral paketleri,
aynı ortak FP32 ağırlıklar, 128×128 tile, group128. Ağırlıklar yeniden
kuantize edilmez. Bir bloğun yedi projeksiyonu birlikte W4 veya W6 olur.
Modelin tamamında W4 olan taban üzerine üçüncü aşamanın hizalı okuma
maliyetinin 8/32 veya 16/32'si kadar bütçe eklenir. 32 bloğun maliyetleri
manifestten eşit çıkmazsa bu seçici kullanılmaz. Çalışma zamanındaki seçici
GPU/RAM base önbelleği ayrı bir karardır; bit bütçesi KV bütçesi değildir.

- Veri: aynı sabit WikiText-2 raw revizyonu, Mistral tokenizer, BOS/EOS ekleme yok.
  Eğitim dosyasında 16, ayrı test dosyasında 32 eşit dilimin ortasından 129 ID;
  2.048 kalibrasyon ve 4.096 test hedefi. Yeni Mistral testi; corpus daha önce
  TinyLlama çalışmalarında kullanılmıştı. Eski Mistral validation çıktıları seçimde yok.
- Eğitimde önce özgün BF16 değerleri FP32 aritmetik ile çalıştır, 32 bloğun
  özgün çıkışlarını kaydet. W4 ve W6 için aynı ileri geçişte iki dal:
  birincisinde her bloğa özgün girdi verilir (yerel hata), diğerinde önceki
  kuantize bloğun çıktısı verilir (biriken hata). Ölçüt: pencere ve blok
  başına kare hata toplamı / özgün çıkışın kare toplamı. İlk ortalama bağıl
  RMS >0,10 katmanını ayrıca raporla; bu eşiği aşmak tek başına nedensellik değildir.
- Skor: 16 pencerede ortalama **yerel bağıl kare hata(W4) − hata(W6)**.
  En yüksek skorlu 8 veya 16 blok W6, geri kalanı W4; eşitlikte küçük indeks.
  İki liste test kaybı hesaplanmadan önce dondurulur. Kontroller: tüm W4,
  tüm W6, özgün ağırlık ve blok 0'dan başlayarak her dört/iki bloktan birini
  yükselten iki eşit-bütçe kontrolü. Başarı ölçütü: ilgili bütçede öğrenilen
  seçimin hem W4'ten hem eşit-maliyet kontrolünden daha düşük test NLL'si.
  W6'ya ne kadar yaklaştığı ayrı raporlanır. Sonucu gördükten sonra ayar değiştirilmez.
- Test: batch içindeki pencereler bağımsız, bağlam 128, eager FP32, TF32 kapalı.
  Toplam NLL ve PPL tüm hedeflerden; pencere bazlı eşlenik farklar saklanır.
  Bu tam WikiText, gerçek istek gecikmesi veya rakiplere üstünlük ölçümü değildir.
- Native bağlantı: kalibre edilmiş iki bütçede ilk/son test penceresinin ilk
  dört konumu gerçek SSD→RAM→GPU yolunda; tüm 32.000 logit `atol=rtol=0.002`
  ve argmax aynı olmalı. Gruplar, paket sayısı ve soğuk/ılık ağırlık baytları
  ayrıca kontrol edilir. KV GPU'dadır. Ölçüm, tüm 4.096 hedefin native yol
  üzerinden hesaplandığı anlamına gelmez.
