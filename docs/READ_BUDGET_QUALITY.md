# Mistral-7B: okuma tavanı altında hassasiyet, kalite ve gecikme

## Sonuçtan önce dondurulan protokol (2026-11-25)

- WikiText-2 raw validation, doğrulanmış yerel Mistral tokenizer, BOS/EOS eklemeden.
  292.994 tokenı 32 eşit dilime böl; her dilimin ortasındaki 65 ID'yi al.
  Sekiz eski 129-ID Mistral doğrulama penceresinin hiçbirine değmemeli; değilse
  dur. Hiçbir sonuç yeni pencere, politika veya eşik seçiminde kullanılmaz.
  Pencereler bu Mistral deneyi için yeni; corpus veya modelin eğitim verisi
  hakkında bağımsızlık iddiası yoktur.
- Her pencerede 64 sonraki-token hedefi. Yeni ağırlık cache'i ve GPU KV ile
  başlayan, 8 konum/grup kullanan bir istek düşünülür. Aynı 4 GiB/ileri geçiş
  ağırlık okuma tavanı altında A yalnız W4, B W4 veya W6 seçebilir. 4 GiB
  host, 2.560 MiB CUDA istemci, 256/1.280 MiB GPU/kompakt RAM base cache.
  İlk sekiz konum her iki kolda W4; B sonrasında W6'ya çıkabilmelidir.
  W6-only ve özgün BF16 değerleriyle FP32 hesap yalnız kalite referansıdır.
- Birincil: 32 pencerenin eşlenik ortalama NLL farkı (B−A, doğal log).
  Devam eşiği: ≤−0,05 nat/hedef, en az 24/32 pencerede sıkı iyileşme ve
  pencere üzerinden 10.000 tekrarlı bootstrap %95 aralığının üst sınırı <0
  (NumPy PCG64, seed 20261125). İlk sekiz ve kalan 56 hedef ayrı gösterilir.
  PPL = exp(tüm hedeflerin ortalama NLL'si). Pencereler tüm corpus değildir.
- Kalite: ayrı, sınırsız süreçte FP32 yoğun, tek matrislik oracle; farklı
  konumlardaki hassasiyetler aynı nedensel geçmişte korunur. İlk ve son
  pencerede ilk 19 konum gerçek SSD→RAM→GPU yolunda tekrar hesaplanır:
  8+8 prompt, üç tek-token öğretmen zorlamalı decode. Çıktı serbest üretim
  değil; iki kol da birebir aynı token geçmişini görür. Tüm 32.000 logit
  için atol=rtol=0,002 ve konum başına aynı argmax doğrulama şartıdır.
- Gecikme: birbirini izleyen dört soğuk süreç, sıra ilk pencere A/B, son
  pencere B/A. Model açılışı, prompt ve sıcak tek-konum gecikmeleri ayrılır.
  Disk ölçümü native muhasebe + Linux süreç blok baytları; stage kaynakları
  ve tam FP16 ölçek tablosu açık. Aynı tavan eşit tüketim değildir.
  İki çift/altı decode ölçümü genel servis gecikmesi veya Pareto üstünlüğü
  için yeterli değildir. Kalite eşiğinin geçilmesi varsayılanı değiştirmez.

İkincil, betimleyici kontrol (kalite değerleri incelenmeden eklendi):
yerel llama.cpp b6000 Q4_K_M ve Q6_K modellerine de aynı 32×64 girdi
ve sonraki-token hedefleri verilir. Tüm katmanlar GPU'da, her pencere
başında KV sıfırlanır. Bunlar **yalnız kalite** kontrolleridir; bu kipin
tüketim ve süresi sınırlı HARP-Q koşularıyla karşılaştırılmaz.
