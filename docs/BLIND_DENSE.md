# Mistral-7B: daha önce denenmemiş istemlerde eş bütçeli karşılaştırma

Bu protokol yeni üretim skorları veya süreleri görülmeden sabitlendi.
Önceki [sekizli panel](CONFIRM_EIGHT.md) taslak fırsatları görüldükten
sonra ölçülmüştü. Burada tekrar oranına veya model çıktısına bakarak
istem seçilmez. Yeni model/veri indirilmez.

**Örneklem:** Yerel WikiText-2 test token akışını altı eşit aralığa böl.
Her birinde merkeze en yakın 48 tokenı al (eşitlikte önceki konum).
Önceki Mistral test kayıtlarının 320 aralığına ve diğer seçilmiş aralıklara
en az 64 token mesafe bırak. İlk 16 ID test akışında tekil olmalı ve
eğitim/doğrulama akışının hiçbir yerinde aynen bulunmamalı. Bu yalnızca
projedeki sabitlenmiş deneylerle ayrıklıktır, modelin ön eğitimine ilişkin
bir iddia değildir. İlk 16 ID prompt; sonraki 32 ID **ayrı dosyada** kalır
ve serbest üretime asla verilmez. Süreç model çalıştırmadan iki dosyanın
ve çalışma sırasının özetini mühürler.

**Tasarım:** Aynı altı istem × iki sistem belleği tavanı (2/4 GiB, sıfır
swap) × üç yol (seri HARP-Q, geçmiş taslağını doğrulayan HARP-Q, llama.cpp
Q4_K_M hibrit, 14/33 GPU katmanı): 36 bağımsız soğuk çalışma. GPU istemci
tavanı 2.560 MiB, tek RTX 4090. Altı olası kol sırası her bütçede birer
kez; bütçelerin ilk çalışma sırası dönüşümlü. HARP-Q'da 256 MiB GPU,
256/1.280 MiB RAM ağırlık cache'i, adım başına 4 GiB hizalı okuma sınırı.
Dar bütçede W4, genişte ilk sekiz girdi W4 sonra W6 beklenir; gerçek
prefix ve okuma ayrıca denetlenir. Geniş zarfın doğrulaması burada
deneyseldir; kullanıcı CLI'ında varsayılan davranış değişmez. Etkin KV
GPU'da, ısınma yok, ilk EOS veya 32 token. Başarısız/erken biten/hız
kazandırmayan örnekler kalır; olumlu tekrar seçme veya değiştirme yoktur.

**Ölçütler:** Her bütçede ayrı toplam tamamlanma; HARP-Q için önceden
kullanılan ≥%8 süre azalması, hiçbir istemde >%5 gerileme olmaması ve
seri/doğrulamalı greedy/skor eşliği (atol=rtol=0,002). HARP-Q ve
llama.cpp farklı cevap verebileceğinden ortak çıktı sayısına erişme
süresi ile gerçek EOS/32 tamamlanma süreleri ayrı; ilk token, yayımlanan
ID sayısı, süreç blok okumaları ve HARP-Q hizalı ağırlık/H2D baytları
ayrı raporlanır. Eksik kol için hız kazanımı hesaplanmaz. Bağımsız kalite
ölçüsü aynı 6 × 32 gerçek korpus hedefinde token başına negatif log
olasılığıdır; HARP-Q'nun asıl hassasiyet geçmişi ve Q4'ün hibrit yerleşimi
korunmalıdır. Rakibe karşı kalite–gecikme kazanımı için aynı bütçede hem
ortalama kayıp hem de ortak uzunlukta toplam süre daha düşük olmalı.
Altı istem ve tek GPU yayın düzeyinde genelleme veya p95 kanıtı değildir.
