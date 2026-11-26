# RTX 4090: Mistral-7B paket çekirdeğinin uzun üretim sınaması

Ön kayıt: [dört tokenlık deneyde](PACKET_KERNEL.md) değişen tek şey GPU'nun
paketi işleyen çekirdeğiydi. Bu sınamada aynı iki derlenmiş kütüphaneyi,
aynı onarılmış Mistral-7B ağırlıklarını ve [önceden seçilmiş iki
istemi](ROW_CLOCK.md) kullanıyoruz. Eski yerleşik çıkış katmanının
süreleri kontrol olarak kullanılamaz.

Her istem × 2 veya 4 GiB host sınırı × iki ters sıra × iki çekirdek =
16 ayrı soğuk süreç. Batch 1, bağlam tavanı 128, prefill sekizer token,
greedy, ilk EOS veya en fazla 32 yeni token. GPU paket cache'i 1152 MiB;
RAM paket cache'i 256 / 1280 MiB; swap kapalı, denetlenmiş CUDA MPS sınırı
2560 MiB. Her forward için **girdi satırları + ağırlık paketleri + 250 MiB
çıkış katmanı** birleşik hizalı okuma tavanı 4 GiB. Katman bazlı W4/W6.
Aktif KV GPU'da. Yeni ağırlık indirme ve Nsight profillemesi yok.

Gözlemci Python işçisini başlatmadan önce saati başlatır; yayımlanan her
tokenı dış süreçte zamanlar. Python açılışı ve prefill ilk tokendadır;
skorlar son token yayımlandıktan sonra CPU'ya kopyalanır. Her istem ve
bütçede dört koşunun bütün FP32 skorları, tokenları, model girdileri,
katman seçimleri ve uygulama aktarım sayaçları birebir aynı olmalıdır.
Her forward için üç kaynağın fiziksel okuma muhasebesi ayrıca denetlenir.
Eksik, hatalı veya farklı işi yapan koşulardan sonuç çıkarılmaz.

Her bütçe ve metrik için (ilk token, son token, ilk tokendan sonraki
aralıkların medyanı) dört eşli karşılaştırmanın **her birinde en az %5**
azalma gerekiyor. Tek tokenlık EOS olursa aralık ölçüsü o bütçede geçmez.
Tüm eşli değerler, olumsuz sonuçlar ve gerçek uzunluklar korunur. Bu test
genel kalite, ggml hızı veya farklı kartlara taşınabilirlik testi değildir.

Ubuntu'da yeni bir çıkış diziniyle, mevcut özel model kopyaları üzerinden:

```sh
PYTHONPATH=src:scripts "$PY" scripts/row_clock_run.py panel "$ROW_INDEX" "$NEW_PANEL" \
    --packet "$MATCHED_PACKET_STUDY" "$SEALED_HEAD"
```

Kaynak kimliği, kütüphane parmak izleri, süreç kanıtları ve token saatleri
kaydedilir; başarısız koşunun üstüne yazılmaz.

Ölçüm kaynağı `b15f5e7`. Ayrı CPU denetimi ilk EOS, bütün 32 bin logit,
katman kararları, girişte tekrarlanan token satırları, hizalanmış dosya-sonu
okumaları ve gerçek çıkış parçası sayısı dahil her geçişi yeniden denetler.
Fiziksel süreç blok okumalarının eşitliği bir kabul şartı değildir: işletim
sisteminin kütüphane okumaları da bu sayaca dahildir. Bunlar ayrı raporlanır.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 "$PY" scripts/audit_packet_clock.py "$NEW_PANEL" "$NEW_REPORT"
```

## Sonuç: 16 soğuk Mistral-7B süreci

Ubuntu 24.04.4 LTS, Linux 6.11.0-28, RTX 4090/SM89, sürücü 580.178.04,
CUDA toolkit 12.0, Samsung 980 PRO/ext4. Batch 1, ek ısınma yok; 26 ve
35 tokenlık iki istem. 16/16 süreç bellek sınırları içinde, OOM olmadan
32 token üretti. Her istem ve bütçenin dört koşusunda çıktılar, bütün
FP32 skorları, hassasiyet kararları ve uygulama trafiği birebir aynıydı.
Toplam 984 konum × 32.000 skor kontrol edildi; tekrarlar bağımsız dil
örnekleri değil. Ubuntu denetleyicisinin 494 CPU testi geçti.

| Host sınırı | Ölçü | Genel çekirdek (s) | Özelleştirilmiş (s) | Eşli gecikme azalması (%) |
|---|---|---:|---:|---|
| 2 GiB | İlk token | 22,477–27,959 | 19,913–24,537 | 11,27 / 11,50 / 12,24 / 12,51 |
| 2 GiB | 32. token | 168,021–174,047 | 156,872–162,294 | 6,26 / 6,64 / 6,53 / 7,30 |
| 2 GiB | Sıcak token aralığı | 4,691–4,710 | 4,416–4,438 | 5,50 / 5,85 / 5,56 / 6,21 |
| 4 GiB | İlk token | 23,284–28,878 | 20,573–25,161 | 11,65 / 11,92 / 12,54 / 13,01 |
| 4 GiB | 32. token | 173,122–178,711 | 161,372–165,579 | 6,79 / 7,03 / 7,18 / 7,55 |
| 4 GiB | Sıcak token aralığı | 4,827–4,849 | 4,517–4,542 | 6,02 / 6,32 / 6,25 / 6,49 |

Saniye sütunları dört ayrı sürecin en küçük ve en büyük değeridir; sıcak
ölçü, süreç içindeki 31 aralığın medyanıdır. Yüzdeler aralık uçlarından
değil, **aynı istem ve sıradaki** genel çekirdeğe göre hesaplandı:
köprü (iki sıra), veritabanı (iki sıra). Altı hücrenin her birinde dört
çift de önceden seçilen %5 eşiğini geçti. Bu, aynı SSD→RAM→GPU yolunda
çekirdek değişiminin etkisidir. llama.cpp'ye üstünlük, genel dil kalitesi
veya yerleşik W4'te statik çekirdeğin %85'ine ulaşıldığı anlamına gelmez.

İki istemde de 32 çıktı üretilmesine rağmen, giriş + projeksiyon + çıkış
için istem başına toplam hizalı okuma 132,44–143,32 GiB, GPU'ya toplam
ağırlık aktarımı 144,68–165,82 GiB oldu. Bunlar **birikimli trafik**,
aynı anda tutulması gereken bellek değil. Swap kapalı cgroup'un ölçülen
tepesi 2 GiB sınırında 1,1156–1,1170 GiB, 4 GiB'de 1,7973–1,7981 GiB.

Özel Ubuntu kökü: `/home/ilkergalipatak/harpq-sustained-packet.ebxxF5`.
Plan SHA-256: `32672b175403653f6d55bf2b6c31d9ffe4870e32472b1b239c7feef20dc65c3e`.
Bağımsız `audit.json` SHA-256:
`074b88f6d5f5b21fa401022e53b487114a426e8a0e6aa21aba6c65dd970b13e2`.

**Bağımsız sayısal kontrol (zamanlamanın dışında):** Her istem ve bütçenin
ortak yolunu bir kez daha çözer. Yerleşik giriş/çıkış, tek tek yoğun FP32'ye
açılan kuantize matrisler, KV kullanmadan tek nedensel geçiş. Her katmanda
geçmiş konumların W4/W6 hassasiyetleri korunur. İstem konumları dahil her
logit için `atol=rtol=0.002`, her konumda aynı argmax, tüm greedy ID'ler
ve 224 projeksiyon sırası şarttır. Bu, orijinal BF16 modele karşı bir dil
kalitesi testi değildir. Deney ve ilk denetim bitmeden GPU'yu çalıştırma.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 "$PY" scripts/replay_packet_clock.py \
    "$NEW_PANEL" "$NEW_REPORT" "$MATCHED_PACKET_STUDY" "$NEW_DENSE_DIR"
```

**Yoğun tekrar sonucu:** Önce Ubuntu'da 496 CPU testi geçti. Bağımsız
RTX 4090 hesabı dört geçmişin her birinde 224 projeksiyonun tamamından
geçti. Köprüde 57, veritabanında 66 konum (her bütçe için); toplam
246 konum × 32.000 sözlük girdisi = 7.872.000 FP32 skor tolerans içinde.
Her konumun birinci seçimi aynı, dolayısıyla 128/128 üretilen token aynı.
En büyük mutlak fark köprüde 2/4 GiB için sırasıyla 0,00001526 /
0,00002575; veritabanında 0,00003958 / 0,00003147. Bu sonuç profilli
veya zamanlı yolun kendi çıktısını kendisiyle karşılaştırması değildir;
sayısal yakınlık bit düzeyinde özdeşlik olarak yorumlanmamalı.
`dense/summary.json` SHA-256:
`f96366ad950e320b39d1b066b1070254a376c740ceb8cdc0ab00a0a1f232df2e`.

### Özgün checkpoint ile dil davranışı (ayrı tanı)

Yukarıdaki hız eşiği değişmez. Eşli panel ve kuantize yoğun tekrar
doğrulandıktan sonra, mevcut iki resmî Mistral shard'ının SHA'ları kontrol
edilir. Kaynak ağırlıklar matris matris FP32'ye açılır; 224 projeksiyonun
tamamıyla KV'siz nedensel hesap yapılır. Bu işlem zamanlanmaz. Yeni model
veya veri kümesi indirilmez.

1. **Aynı etiketlerde:** iki istemin kendi tokenları kullanılır. BOS hedef
   değildir; son istem konumundan tahmin edilen ilk üretilmiş token da bu
   hesaba girmez. İstem ve bellek sınırı bazında özgün ve HARP-Q ortalama
   negatif log-olasılığı (nat/token) ayrı raporlanır.
2. **Üretilen metinde:** her HARP-Q cevabının gerçek geçmişinde özgün
   modelin top-1 seçimi ve KL(özgün‖HARP-Q) hesaplanır. İki bellek sınırı
   farklı metne yönelirse eşli karşılaştırma ilk farklı karar **dahil** o
   noktada biter; sonraki geçmişlerin ölçüleri yalnız kendi cevabına aittir.
   Özgün modelin ortak konumlardaki skorları ayrıca karşılaştırılır.

Ters sıra tekrarları yeni dil örneği sayılmaz. İki istem; genel dil
kalitesini, kör korpus perplexity'sini veya rakiplere Pareto üstünlüğünü
kanıtlamaz. Bu, aynı kuantize ağırlıklara karşı kernel doğrulamasından ayrıdır.

**Özgün checkpoint sonucu:** İki resmî shard doğrulandı; özgün ağırlıklar
FP32'ye genişletilerek tüm model aynı girişlerde çalıştırıldı.
NLL aynı gerçek istem etiketlerindedir (nat/token, düşük daha iyi).
Son sütunda ise özgün model, ilgili HARP-Q yanıtının *kendi* geçmişini
görür; iki yanıt ayrıştıktan sonra aynı soruya verilmiş iki karar değildir.

| İstem | Etiket | Özgün NLL | 2 GiB NLL | 4 GiB NLL | Kendi geçmişinde özgün top-1 ile eşleşme (2 / 4 GiB) |
|---|---:|---:|---:|---:|---:|
| Köprü | 25 | 2,6662 | 2,6904 | 2,6918 | 23/32 · 24/32 |
| Veritabanı | 34 | 2,8677 | 2,9206 | 2,9112 | 26/32 · 29/32 |

Ortak geçmişteki üretim kararlarına inince köprüde 2/2 ve 1/2, veritabanında
5/6 ve 4/6 eşleşti (dar / geniş). İki geniş-bütçe yanıtında da aynı
aykırı ID **21984** (`GroupLayout`) seçildi. Köprüde 16. kararda özgün sıra
6.897; bu noktada bütçelerin geçmişleri zaten farklı. Veritabanında 6.
kararda özgün sıra **11.314**; iki bütçe **birebir aynı geçmişi** görüyor.
Bu son konumda `logit[21984] − logit[13]` (13 = yeni satır) özgünde
−19,32246, dar bütçede −0,46608, genişte +1,49999. Yalnızca geniş
bütçede argmax'ın değişmesi, sapmanın yalnızca geniş bütçede başladığı
anlamına gelmez. Tokenı yasaklamak veya iki örneği kalibrasyon verisine
katmak bu bulgunun testi değildir.

Rapor `language.json` SHA-256:
`404197d807e52710402ae591c1bc966eab7b618e3b32ab782323563ea80c1b11`.

**İlk sıra: yerleşim gözlemi, hız sonucu değil.** Ubuntu
`harpq-sustained-packet.ebxxF5/panel/case-00` … `case-07` kayıtlarında,
iki istem × iki bellek sınırındaki dört çiftin tamamında iki çekirdeğin
32 çıktı ID'si, bütün skor dosyasının SHA'sı, gerçek girişleri ve okuma
kararları aynı. Sıcak decode sırasında dar zarfta 23/32 katman W6
(kalan dokuz W4), geniş zarfta 32/32 katman W6. İki bellek sınırının
cevapları köprü isteminde ikinci, veritabanı isteminde altıncı çıktı
ID'sinde ayrılıyor. Bu nedenle farklı geçmişleri aynı kalite örneği gibi
eşlemiyoruz. Bu sekiz koşuda üç kaynağa toplam yüklenen hizalı okuma
geçiş başına 4.058.009.600–4.275.855.360 B (3,78–3,98 GiB).
Bu, NAND donanım sayacı veya token başına sabit maliyet değildir; çok
tokenlı prefill de dahildir. Dense modelin tüm katmanları her geçişte
hesaplanır; JIT yerleşimin kanıtı, küçük bir SSD trafiği garantisi değil.
Ters sıra, tüm izlerin bağımsız denetimi ve kalite hakemi bu gözlemden ayrıdır.

**RAM artınca hangi veri hareketi değişti?** İlk sekiz sürecin
`model.json → result.traffic.decode` sayaçlarını süreç başına 31 sıcak
geçişe böldük. İlk çıktı prefill'den gelir; payda 32 değildir. Her bütçede
iki istem ve iki çekirdek aşağıdaki aynı ortalamayı verdi. Tablo **yalnız
projeksiyonları** sayar; giriş satırları ve çıkış matrisi dahil değildir.

| Sıcak geçiş başına ortalama | 2 GiB host | 4 GiB host |
|---|---:|---:|
| İstenen paket parçası | 32.016 | 35.328 |
| GPU / RAM önbelleği isabeti (adet) | 4.608 / 1.926 | 4.608 / 7.168 |
| SSD'den hizalı okuma (B) | 4.013.547.520 | 3.795.845.120 |
| GPU'ya ağırlık aktarımı (B) | 4.185.152.832 | 4.706.623.488 |

Geniş bütçede daha çok katman W6'ya yükseldi. Daha çok RAM isabetiyle
SSD okuması %5,42 **azaldı**, fakat GPU'ya giden ağırlık %12,46 **arttı**.
Üç katmanı tek bir “taşınan bayt” sayısı olarak yorumlamak bu karşıt
değişimi gizler. Bunlar uygulamanın tamamlanan istek sayaçlarıdır; SSD
bekleme süresini, fiziksel NAND trafiğini veya PCIe kullanım yüzdesini ölçmez.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 "$PY" \
  scripts/score_packet_language.py score "$STUDY" "$NEW_OUTPUT" "$NEW_REPORT" \
  --pilot "$ORIGINAL_PILOT" --matched "$MATCHED_PACKET_STUDY"
```
