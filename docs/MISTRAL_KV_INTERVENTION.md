# Mistral-7B: başlangıç KV geçmişini ayırma

Ölçüm öncesi protokol. Önceki [prompt deneyinde](MISTRAL_CAUSAL_SIGNAL.md)
yalnız ilk sekiz konumu değiştirmek sonraki kaybı artırdı. Aynı 32 WikiText
train-fit penceresinde, aynı 3.840 hedefi kullanarak **bu farkı açıklıyoruz**;
bunlar yeni test verileri değildir. Yeni checkpoint indirmesi yok.

- A: ilk sekiz konum W4. B: yalnız bu sekiz konumda, blok 0 ve 1'in
  Q/K/V/O projeksiyonları W6, gerisi W4. İki gerçek KV geçmişini GPU'da üret.
- Aynı 120 suffix girdisini W4 ile yürüt. Her katmanda A'dan K ve V,
  B'den yalnız K, yalnız V, ikisi; ayrıca B'den ikisini yalnız 0–1
  veya yalnız 2–31 katmanlarında al. Etkileşimleri NLL ölçeğinde raporla.
  Bu dört hibrit geçmiş tanısaldır; üretimde iki prompt hesaplamayı önermiyoruz.
- İki saf geçmiş, önceki tek geçişli çalışmanın ilgili **bütün** suffix
  logitlerine uymalı (rtol=atol=0,002); argmax farklarının sayısını ver.
  Her kolun GPU kaybını CPU FP64 ile doğrula (rtol=atol=0,00002).
- Ek uygulanabilir kontrol: aynı sekiz projeksiyonun üçüncü aşamasını aynı
  sekiz adım boyunca ama 8–15 konumlarında iste; diğer her şey W4. İlk
  sekizde W6 olan politika ile aynı toplam paketleri ister. W4'ten kötü
  bir politikayı geçmek tek başına kazanım değildir. Varsayılanı değiştirme.
- JIT kontrolü: ilk fit penceresinin aynı 16 girdisi, ayrı soğuk oturumlarda
  erken/geç zamanlama. Gerçek SSD, RAM, H2D sayaçları ve tüm logit/argmax'lar
  (rtol=atol=0,002) referansla karşılaştırılır. Sayım uygulama düzeyindedir;
  yoğun kalite koşusu bir SSD hız veya üretim gecikmesi ölçümü değildir.
  KV yalnız GPU'da kalır; dosyaya yazılmaz.
