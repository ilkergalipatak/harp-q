# Mistral-7B: eşit ek paket bütçesinde dört down katmanı

Ön kayıt. Önceki [tam-model tanısının](MISTRAL_FULL_LEAF_NLL.md) test
panelleri yeniden birincil kanıt olamaz. Yeni WikiText-train 32, WikiText-test
64, Shakespeare 64 pencere × 64 hedef; dondurulan mühür
`2ae30833e00cc7025efd187d4c295c8625d496ab79098c1a1869b0d6e1e6cccb`.
Önceki panel ve diziler dışlanır. Kanal düzenleri ve eğitimden sıralı sabit
sayfalar önceki eğitim çalışmasından aynen korunur; yeni testte ayar yapılmaz.

1. Ortak attention W8, gate W4, up W4, down W6. Yaprak, dört up çıktı
   satırının 4 KiB W6 düzeltmesidir. Kontrol: 32×924 sayfa. Aday:
   32×472 sayfa + dört katmanda down W8'e geçmek için hizalı tam dördüncü
   paket (katman başına 14,125 MiB). İkisi de **121.110.528 bayt/token**
   mantıksal, cache'siz ek okuma. İki yerleşimin de dinamik ve sabit
   sayfalı kontrolünü çalıştır. Toplam GPU/RAM eşitliği veya hız iddiası yok.
2. Yeni eğitim panelinde 472 dinamik sayfa ile tam model. Her down katmanını
   tek başına W8'e çıkar, 32 eğitim penceresinde gerçek sonraki-token NLL
   farklarının ortalamasına göre en iyi dört katmanı seç (eşitlikte düşük
   katman kimliği). Bu adım **eğitim hedef tokenlarını kullanır**. Dört
   eğitim kopyası bağımsız batch öğeleridir; hepsi kontrolken 32 pencere
   kaybı birebir eşleşmeli. Seçilen dörtlüyü birlikte yeniden optimize etme.
3. Sonuçları açmadan tek bir aday: dinamik 472 + seçili dört down. İki yeni
   panelde ayrı ayrı, dinamik 924, sabit 924 ve aynı dört down ile sabit 472
   kontrolüne karşı eşlenmiş ΔNLL'nin %95 tek yanlı üst sınırı <0 olmalı.
   Aynı kimliklerle llama.cpp Q4_K_M'ye karşı üst sınır ≤ln(1,01). Önceki
   gibi komşu iki pencereyi bir grup say, sabit tohumlu 10.000 bootstrap.
   Bir panel bile geçmezse politika varsayılan veya aile geçişi olmaz.
4. Eski WikiText panelinin dinamik ve sabit 924 kollarını yeniden üret.
   Dış kontrol de tarihsel paneli yeniden üretmeli. Kalite işçisi tüm up W6
   dosyalarını okur; seçilen sayfaların mantıksal faturası fiziksel SSD
   ölçümü değildir. Yeni model veya veri indirilmez.

**Ayrı fiziksel doğruluk tanığı, kalite eşiğinden bağımsız.** İki
yerleşimin her biri için yeni yoğun ve fiziksel süreç. Dört bilinen
prompt kimliğini sırayla birer token besle, ardından önceki tahmini iki
kez geri besle: 6 tam ileri geçiş ve prompt sonundan 3 greedy tahmin.
Her konumda bütün 32 gate kararı tıpatıp aynı olmalı; tüm 32.000 logitte
en büyük mutlak fark ≤0,003, konum başına göreli L2 ≤1e−4 ve argmax aynı.
KV GPU'da kalır. Fiziksel süreçte orijinal up dosyaları ve seçilmeyen
down W8 dosyaları erişilemez. W4 up satırları kayıpsız permüte edilmiştir.
İstenen HQLF0001 sayfaları O_DIRECT ile hizalı pinned RAM'e okunur,
W4 parent/SHA/CRC doğrulanır, yalnız bundan sonra GPU'ya kopyalanır.
Diğer HQRA projeksiyonları ve W4 up tabanı normal dosya okumalarıdır;
4 KiB doğrudan okuma veya sabit VRAM iddiası bunlara genişletilmez.

## Kör dil deneyi: eski politikaya üstün, dış kontrole karşı karışık

WSL2 Ubuntu/ext4, tek RTX 4090 (GPU 0), Windows sürücü 610.88,
PyTorch 2.7.1+cu126, TF32 kapalı. Mistral-7B-v0.1, mevcut iki sabit
shard, 32 katman, 224 projeksiyon. Eğitimde her biri 32×64 olan dört
bağımsız kopya aynı GPU batch'inde; eş kontrol kopyalarının pencere
skorları özdeş. 32 ayrı tek-katman müdahalesinden **1, 24, 29, 30**
seçildi (sıfır tabanlı). Bunların eğitim ΔNLL'si sırasıyla −0,027165,
−0,000310, −0,000496, −0,001238. İyileşme tek bir katmanda yoğunlaşmış;
bu dört tekil fark toplanıp yeni panel tahmini olarak kullanılmadı.
Testte bağlam 64, HARP batch 64, dış kontrol aynı kimliklerin iki yarısı.
Sonuçlar NLL'den hesaplanmış perplexity; düşük daha iyi.

| Yol | WikiText-test | Shakespeare |
|---|---:|---:|
| llama.cpp Q4_K_M | 17,457 | 21,978 |
| 924 up sabit | 18,221 | 23,087 |
| 924 up dinamik | 18,163 | 22,956 |
| Dört down + 472 up sabit | 17,630 | 21,875 |
| **Dört down + 472 up dinamik** | **17,585** | **21,743** |

| Aday eksi kontrol, ΔNLL / %95 tek-yanlı üst sınır (nat/token) | WikiText-test | Shakespeare |
|---|---:|---:|
| Eski dinamik | −0,03236 / −0,02509 | −0,05427 / −0,04316 |
| Eski sabit | −0,03552 / −0,02760 | −0,05998 / −0,04847 |
| Aynı dört down ile sabit | −0,00255 / **+0,00035** | −0,00604 / −0,00290 |
| Dış kontrol | +0,00733 / **+0,01499** | −0,01076 / −0,00029 |

İki panelde de bütçeyi dört down'a taşımak eski yerleşimi geçiyor.
Shakespeare dört kapıyı da geçti. WikiText'te ne son sayfaları dinamik
seçmenin küçük katkısı ne de dış kontrole karşı %1 marjı doğrulandı.
İki-panelli birincil sonuç **geçmedi**. Bütün model projeksiyonlarının
paylaşılan batched kalite işçisindeki okuması eski kolda 5.337.251.840,
yeni kolda 5.396.496.384 B/panel; bu işçi bütün up W6'yı gördüğü için
eşit gerçek dosya okumasını kanıtlamaz. Önceki 924'lerin dinamik ve sabit
pencere skorları ile 4.096×32 seçim hash'leri ise arşivle birebir eşleşti.

**Yeni doğrulamanın gücü.** Pilot çiftleri üzerinden tek-yanlı %5 ve
%80 güç için normal yaklaşımla pencere sayısı
`2 ceil(((z₀.₉₅+z₀.₈₀) s / (marj−Δ))²)`. WikiText'te dış kıyas yaklaşık
1.292, sabit kıyas yaklaşık 192 pencere ister. Metnin 334.660 tokenından
959 önceki aralığı ve 64-token koruma boşluklarını çıkarınca en fazla
1.243 yeni pencere sığar; 12-token dizi çakışmaları bunu daha da azaltabilir.
Shakespeare'de karşılıkları 40 / 42, konumsal tavan 2.053. Bunlar tek tek
karşılaştırmalar için pilot etki ve varyansına bağlı **tasarım tahmini**;
garanti veya yeni doğrulama değildir. Aynı paneli tekrar ölçmek yerine
politika sabitken ayrı metin planla. Hesap `scripts/qswap_capacity.py`,
çıktı SHA-256 `5bbc2acfb80c5c161aab53694c6e7e44eac48f8245b975d2f48e38e5fff366b8`.

### Tekrarlama

WSL çalışma kökü `qswap.BHjozY`. Önceki hazırlığın
`freeze_qgroup.py` komutuna `--after-lang PRIOR_LANG/panels` eklenir.
`PYTHONPATH=src:scripts python scripts/launch_qlang.py JOB PARENT STUDY EXTERNAL ANCHOR MODEL CRC --swap PRIOR_LANG`:
işler sırayla `external replay probe wiki play`. GPU maskesi ve her iş
başındaki iki boş örnek kontrol edilir; 4 GiB host cgroup, swap yok,
toplam VRAM sınırı yok. CPU denetimi:
`scripts/audit_qswap.py STUDY PRIOR_LANG ANCHOR`, ardından şu beş özet:

```text
3fac3fe4f4a174871febea19b0196f286387bf884c68c74f0325a2d2b33507df
d50bd4ca58e40919e0d8c01555a29c6bd96d9cb556539bae6e24804cdaab0fac
d431e6853e8b93caf55a77fa0145720bc3adcd6eaf3b6a981f049910b6c7d9f8
64b27f28e08d42697b9123fb0ed112b3190adabec50d916b28f3b3b84b2466d3
b8edae41f372ee3e9223a8b2c821272cc7838a57b4db4ebd80c6bda196b91569
```

WSL ve Mac ana denetimi SHA-256
`c564f869c3acfeea55797dd43910ed0c0f9a88f587d9605be48888280deed4da`.
