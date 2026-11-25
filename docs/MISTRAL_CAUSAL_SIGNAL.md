# Mistral-7B: ilk sekiz aktivasyonla eşit maliyetli residual seçimi

**Ölçüm öncesi protokol – 25 Kasım 2026.** Mevcut group128 paketleri, aynı
224 projeksiyon, W4 taban (iki stage), W6 ek üçüncü stage. İki ayrı soru:
erken iki bloğu yükseltirken kayıp attention mı MLP mi değişince büyüyor;
ileride okunacak sekiz bloğu belirlemek için önceden gözlenebilir tek bir
aktivasyon özeti yeterli mi? Önceki başarısız profil terfi ettirilmiyor.

- WikiText-2 raw, sabit Mistral tokenizer, 129 ID, yeni ve ayrık 32'şer pencere:
  train-fit/gate ve yalnız gate geçerse test-confirm. Merkezler
  `floor(N*(8*i+k)/256)`, k sırasıyla 1/3/7; başlangıç merkez−64.
  Önceki iki Mistral protokolüyle örtüşen aralıklar veya aynı pencere yasak.
- Her koşulda konum 0..7 W4, aynı nedensel geçmiş; 8..127'de seçilen
  projeksiyonlar W6. Sadece bu 120 konumun sonraki-token kaybını puanla
  (3.840 hedef/split). Statik kontroller orta (blok 12..19), düzenli
  (0,4,..28), W4 ve 8. konumdan itibaren tümü W6. Fit üzerinde ayrıca
  yalnız 0–1 attention, yalnız 0–1 MLP ve ikisini birlikte çalıştır;
  W4'e göre NLL ana etkilerini ve sonlu etkileşim farkını raporla.
  Bu tanı eşit bayt çalışması değil; hangi projeksiyon ailesine müdahalenin
  downstream kaybı değiştirdiğini ölçer, özgün BF16'dan ilk sapmayı değil.
- Tek özellik: W4 blok 1 çıkışında ilk sekiz tokenın her birinde
  `max(abs(h))/sqrt(mean(h²))`, ardından sekiz değerin ortalaması (FP64).
  GPU'da toplanabilir; hedef, sonraki girdi veya başka profilin ileri geçişi
  gerekmez. Fit'te en iyi sabit kolu seç (eşitlikte orta); üç kesim: sıralı
  32 değerin 8/16/24. ve sonraki değerlerinin ortası. Her iki yön; her yaprakta
  ≥8 pencere. Ortalama NLL kazancı en iyi sabite göre ≥0,02 değilse sabit kal.
  Eşit adayda önce küçük kesim, sonra düşük özellikte orta kol tercih edilir.
- Gate'te ilk sekizden hesaplanan karar tüm kalan konumlar için sabittir.
  Dinamik kol iki eşit-bayt sabitin **her birine** karşı ortalama ≥0,05 nat
  kazanmalı; W4'ten iyi olmalı. En iyi fit sabitine karşı en az 2/3 pencerede
  kayıp artışı ≤0,01 nat olmalı; gerçekten iki kol da kullanılmalı. Oracle
  (pencere başına sonradan en düşük kayıp) yalnız üst sınırdır. Geçmezse
  test-confirm puanlanmaz. Geçerse aynı şartlar ayrı testte uygulanır. Eski
  skorlar yeni veri sayılmaz, WikiText farklı bir corpus değildir.
- Ayrı mühendislik deneyi, kalite terfisi değil: fit sinyal medyanında
  düşük→orta / yüksek→düzenli sabit anahtar; gate sinyalinin en küçük ve en
  büyük olduğu iki pencerede 8 W4 + 2 seçilmiş adım. Oturumdaki önbelleğin
  doluluğu korunur, pencereler arasında KV ve sinyal sıfırlanır. Seçilen
  koldaki 20×32.000 logit bağımsız yoğun karşılığa (tüm argmax aynı,
  atol=rtol=0.002) ve adım başına aşama/SSD/H2D sayımlarına uymalı.
  Böylece kalite sonucu olumsuz olsa bile yeni mekanizmanın gerçekten
  etiket kullanmadan SSD→RAM→GPU kararına bağlanıp bağlanmadığı ayrı ölçülür.

**Ek keşifsel zaman müdahalesi.** 32 fit penceresinde W4 geçmiş altında
attention ve MLP müdahalelerinin büyük bir kayıp artışı vermediği görüldükten
sonra tanımlandı. Aynı fit ID'lerinde attention, MLP ve ikisi için ilk iki
blokta ayrı ayrı dört koşul: hiçbir konumda, yalnız 0..7, yalnız 8..127,
bütün konumlarda W6. Diğer tüm bloklar W4. Yine yalnız 8..127 için puanla.
W4 ve yalnız-sonra sonuçlarını ilk deneyden kullan; tekrarlanan W4'ün her
logitini ve kaybını kontrol et. Yalnız-başlangıç eksi W4, sonrasında tamamen
aynı ağırlıklar varken prompt geçmişinin etkisini izole eder. Bu, hangi KV
başı veya hangi konumun sebep olduğunu kanıtlamaz. Bu ek analiz eşit-bayt
kıyasına, öğrenilen kurala veya kabul kararına girmez.
