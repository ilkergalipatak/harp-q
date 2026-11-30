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
pencere skorları ile her katmanda 4.096 seçimi kapsayan 32 özet arşivle
birebir eşleşti.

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

## Tam modelde fiziksel seçim: iki yol aynı gerçek projeksiyon baytında

Her iki politika için 6 konum × 32 katmanın tamamında fiziksel işçinin
sıralı sayfa seçim özetleri kendi yoğun referansıyla **birebir** eşleşti.
Altı tam 32.000 elemanlı logit vektöründe en büyük mutlak fark iki kolda
da **0**. Dört prompt tokenından sonra açgözlü üretilen 3 token kimliği
her ikisinde de `10931, 28808, 415`. İki farklı politikanın *birbirleriyle*
tüm logitlerinin eşit olduğu iddia edilmiyor. 64 KV tensörü GPU'da kaldı,
şekilleri her konumda birer arttı; BF16 shard'ları hiçbir işçiye bağlanmadı.

| Kaynak, konum başına | 924 up | Dört down + 472 up |
|---|---:|---:|
| Seçili up sayfaları: O_DIRECT → pinned RAM → GPU | 115,5 MiB | 59 MiB |
| Ek down W8: normal paket okuması | 0 | 56,5 MiB |
| Ortak zorunlu paketler: normal okuma | 4.852.809.728 B | 4.852.809.728 B |
| **Toplam projeksiyon dosyalarından dönen bayt** | **4.973.920.256** | **4.973.920.256** |
| Seçili sayfalarda doğrudan okuma çağrısı min–maks | 14.060–20.357 | 8.828–12.254 |

Bir defalık 32 katalog okuması 4.246.144 B, GPU'daki ortak embedding /
norm / head 1.049.640.960 B; yukarıdaki projeksiyon paydasına dahil değil.
Süreç başına PyTorch CUDA rezervasyon tepeleri sırasıyla 1.707.081.728 ve
1.539.309.568 B; **bunlar toplam süreç VRAM'i veya kesin bellek tasarrufu
değil**. Tablodaki O_DIRECT yalnız optional up için; normal okumalarda
işletim sistemi sayfa önbelleği devrede olabilir. NAND trafiği veya decode
hızı ölçülmedi. Bu yol hâlâ büyük ortak W4/W6/W8 tabanını her token'da
yeniden okuyor ve bir projeksiyonu FP32'ye açıyor; modelin tamamını bir
kerede açmaması onu kendiliğinden hızlı yapmaz.

Tekrar: `scripts/qswap_package.py PACKS PRIOR_MAP CRC NEW_GROUP` (yalnız W4/W6
kaynağından kayıpsız; paketi Git'e ekleme), sonra
`scripts/launch_qswap_wire.py PARENT STUDY PRIOR_LANG HIDDEN_MODEL PACKS SHARED CRC`.
`scripts/audit_qswap_wire.py STUDY ANCHOR` ardından dört kayıt:

```text
392495433a85054bf8c2969fd7d638b0c3020c7658e89d4c25ec13cf03be0a08
5243fb311b8825b52fcfc1880b7333cc15151c92d005bd7859d5b66e5e23e7f8
710e32c5d481675571e65cb79780500711a9851c11c6030c66dae79a98eafc7a
58b7d6199545a86f6792988762ff9218e85a77bf5e37697918945481542ba917
```

Mac/WSL fiziksel denetim SHA-256
`d5054d46f1bc6c3f7f03c89c04369492e757e963e8415cc4c60d273fad9cff37`.
Son kontrol: WSL Python 889/889; Mac Python 865 geçti + 24 açık platform
atlaması; native CTest 13 geçti + 20 açık platform atlaması. Yukarıdaki
işçi SHA'ları bu çalışmanın arşivine aittir; yeni bir donanım/boşluk
telemetrisi aynı matematiksel sonucu verse bile JSON özetini değiştirebilir.
Sıradaki sistem sorusu: bu kesin seçimi koruyarak ortak tabanı sıkıştırılmış
GPU/RAM önbelleğinde tutmak ve matrisin tamamını açmadan hesaplamak, iki
sabit bütçede gerçekten ortalama/p95 gecikmesini düşürüyor mu? Eşit bütçeli
sıralı okuma ve sabit seçimi koru. Model ailesi geçişi açık değildir.
