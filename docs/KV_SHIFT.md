# Aynı baytla K/V residual'ını erkene alma: Mistral-7B

## Ölçümden önceki karar

[Önceki deneyde](READ_BUDGET_QUALITY.md) daha fazla residual okumak kalite
kazandırdı, ama daha fazla disk ve süre gerektirdi. Burada **yalnız zamanlama**
değişir: uzunluğu önceden bilinen 64-token prompt sekiz eşit gruptur.
Referans tüm projeksiyonları ilk grupta W4, kalan yedisinde W6 kullanır.
Aday yalnız 32 katmanın K ve V projeksiyonlarının üçüncü aşamasını son
gruptan ilkine taşır. Canlı KV tensörleri taşınmaz, GPU'da kalır.

- Mevcut WikiText-2 train ve test dosyalarının her birinden 32 ayrı
  65-ID pencere. Başlangıç: `(16*i+11)*N//512-32`, i=0..31. Önceki
  mixed, interactions, signal deneylerinin aynı split'teki tüm 129-ID
  aralıklarıyla kesişim olmamalı. Girdiler herhangi bir kayıp görülmeden
  dondurulur; 32×64 sonraki-token hedefi, teacher forcing, eğitim yok.
- Kalibrasyon: kayıp farkı erken eksi referans; önceki çalışmadaki gibi
  ortalama ≤−0,05 nat/hedef, en az 24/32 sıkı kazanım, pencere bootstrap
  (10.000, seed 20261125) %95 üst sınır <0. Üçü birden geçerse, aynı
  kuralla ayrı test dosyasında doğrulama. Aksi halde **test puanlanmaz**.
  Eşik tutmazsa varsayılan politika değişmez; ikinci aday aranmaz.
- Mekanizma kontrolü sonuç ne olursa olsun: ilk eğitim penceresinin
  64 konumu iki kolda da gerçek native paket yolunda yürütülür. Her
  grupta yüklenebilen tam prefix mevcut olmalı. CRC fallback kabul edilmez.
  Her matris için sekiz geçişte toplam SSD/H2D ve aşama kullanımı iki
  kolda eşit olmalı. Her adımda gerçek Linux blok baytı = native tahsilat
  = bağımsız manifest hesabı, ≤4 GiB. Ayrı yoğun nedensel referansla tüm
  logitler atol=rtol=0,002 ve argmax aynı olmalı. Bu tek çift hız yarışı
  değildir. Tüm kalibrasyon pencerelerinin native yürütüldüğü iddia edilmez.
