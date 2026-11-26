# Gerçek Mixtral üretiminde iki uzman oturumu ne kadar işe yarayabilir?

## Ölçümden önce sabitlenen protokol

[XSum](https://huggingface.co/datasets/marsggbo/xsum_mixtral8x7bInstructv0.1_token_patterns/tree/ae3352654578e625d6140b4767b69872a39dab1a)
ve [WMT16](https://huggingface.co/datasets/marsggbo/wmt16_mixtral8x7bInstructv0.1_token_patterns/tree/0eb8b39bdcd38f52cd5ea9944745f6a4df358963)
yayımlarının tüm satırları: Mixtral-8×7B-**Instruct**-v0.1, 32 katman, top-2/8.
Önceki WikiText kaydı **base** modelin ön dolumuydu; aynı çalışma değiller.
Bu kez yalnız `decode_ids` ve `decode_pattern` kullanılacak; tahmin edilen
yönlendirmeler, girdi metni ve girdi rotaları analiz edilmeyecek.
[Yayımcının toplama kodu](https://github.com/expertflow-dac/expertflow/blob/05fe01591c0abe7b0ac0669ad917b4b2484d98e5/preprocess/gen_decode_pattern.py)
modelin örneklediği tokenı tekrar modele verir; ilk forward'ı ayrı tutar.
Bu kod veri şemasını açıklıyor; arşivin tam olarak bu commit/model hash'iyle
oluşturulduğunu ileri sürmüyoruz. Kaynak model HARP-Q üzerinde çalıştırılmadı.

- İstek ve katman sınırını geçme. İki koltuk **katman başına**; 32 katmana
  yalnız iki paylaşılan koltuk değil. Her istek boş başlar. İlk içerik
  konumu açılış sayısına girer, geçiş paydasına girmez. Birincil panel
  ilk EOS (ID 2) ve sonrasını çıkarır: servis normalde EOS'u sonraki
  forward'a sokmaz. İkincil panel yayımlanmış 16 adımın tamamını kullanır.
- Normal LRU ile şimdiki iki uzmanı korumayı kıyasla. Paydaları ayır:
  katman geçişlerinin kaçında bir açılış önlenir; bir veya daha çok
  katmanda fırsat olan decode geçişi yüzdesi; korumasız toplam açılışlara
  göre azalma (soğuk ilk konum dahil). Ayrıca 32 katman toplamını ve
  dağılımını sakla. Fırsat sayısını milisaniye veya SSD baytı diye sunma.
- CPU'nun iki küme kesişimi ve min/max hesabını, RTX 4090'da 28×28
  çift için ayrı oturum simülasyonundan üretilen tabloyla her pozisyon
  ve katmanda doğrula. Her iki kümenin bütün satırları ve beş kaynak
  SHA-256 doğrulanmazsa birleşik bir başarı raporu verme.
- Gerçek aktarım kontrolü: her kümenin ilk dosyasının **ilk isteği**, katman
  **0**, ilk EOS öncesi tüm pozisyonlar. Boş cache ile açık/kapalı iki ayrı
  native süreç, W6, oturum başına GPU'da 256 MiB, RAM ağırlık cache'i yok.
  Her adımın oturum açılışı, paket SSD/H2D ve çıktı eşitliği simülasyonla
  sınanacak. Sayısal değerler yerel eğitilmiş Mistral-7B FFN'leri ve
  kontrollü aktivasyon/gate; özgün Mixtral ağırlıkları değil. Bu iki
  sıra için saat raporlanmayacak; iki istek bir servis benchmarkı değildir.

## Sonuç: yaklaşık her 11–12 katman geçişinden birinde gereksiz açılış

Her iki yayının beş Parquet dosyası SHA-256 ile doğrulandı; yüklenen
**21.334 kaynak satırı** içinde öngörülen şekilden sapan satır olmadı.
Yalnız EOS öncesi sayıldığında 20.824 satırda en az bir token kaldı.
CPU ve RTX 4090, iki politika için 32 katmanın her konumunda tek tek
aynı açılış sayılarını verdi. Aşağıdaki yüzdelerin paydaları farklı:

| EOS öncesi | XSum | WMT16 |
|---|---:|---:|
| İstek satırı / kullanılan üretilmiş token | 11.334 / 170.986 | 10.000 / 159.901 |
| Ardışık token geçişi | 160.160 | 149.903 |
| Katman geçişi (32 × üst satır) | 5.125.120 | 4.796.896 |
| Bir açılışın önlendiği katman geçişi | 442.542 (%8,63) | 425.751 (%8,88) |
| En az bir katmanda fırsat olan token geçişi | 150.430 (%93,92) | 141.501 (%94,40) |
| Toplam oturum açılışı: normal LRU → korumalı | 7.514.150 → 7.071.608 | 6.933.334 → 6.507.583 |
| Toplam açılış azalması (ilk soğuk açılışlar dahil) | %5,89 | %6,14 |

Örneğin %93,92, **tokenların %93,92 hızlandığı** anlamına gelmez.
Yalnız bir token geçişinde 32 katmandan en az birinin aynı uzmana yeniden
ihtiyaç duyduğunu ve normal LRU'nun o uzmanı erken çıkardığını belirtir.
Önlenen açılış ortalaması geçiş başına sırasıyla 2,76 ve 2,84'tür.
EOS görülen satır sayısı 710 ve 20. Hiç kesmeden 16 konum kullanıldığında
fırsat oranları %8,63 / %8,88, toplam açılış azalması %5,90 / %6,14;
ana yorum değişmedi. Bunlar belirli iki arşivin betimsel oranlarıdır,
bağımsız kullanıcı örneklemi, uzun bağlam veya her toplama ayarı için
güven aralığı değildir. Tam katman sayaçları ve 0–32 fırsat histogramları
makinedeki JSON'dadır.

**Bellek varsayımı:** iki oturum *her katmanda* bir sonraki token'a kadar
korunur. Yerel pilotun uzman başına 256 MiB ayıran bütçesini 32 katmana
aynen çoğaltmak, yalnız uzman ağırlık cache'i için **16 GiB rezervasyon**
ederdi. Bu bir tam model bellek ölçümü değil; attention, KV, paylaşılan
ağırlıklar, çalışma alanları ve aktarma tamponları bunun dışındadır.
Örneğin modelin tamamına yalnız iki ortak uzman yeri verilirse araya
31 farklı katman girer ve bu hesaptaki önceki iki uzman korunamaz.

### Gerçek SSD ve CUDA kopyaları: seçimsiz iki kontrol

Ubuntu 24.04.4, RTX 4090 24.564 MiB, sürücü 580.178.04, Torch 2.7.1+cu126,
Transformers 4.51.3, Samsung 980 PRO 2 TB/ext4. Üç adet 2-bit aşama (W6),
tek istek, iki oturum, 512 MiB GPU ağırlık rezervi, RAM ağırlık cache'i
yok; pinned aktarım tamponu kullanıldı. Her native kol özel dosyaları
soğuk doğrulayarak başladı. İlk istek/ilk katmandaki 16 adımın tamamı:

| Gerçek uzman sırası | Açılış (normal → korumalı) | Her kolda doğrudan paket okuması | Her kolda ağırlık H2D |
|---|---:|---:|---:|
| XSum | 23 → 23 | 3.301.048.320 B | 3.229.094.016 B |
| WMT16 | 21 → 21 | 3.014.000.640 B | 2.948.303.232 B |

Bu iki doğal sırada **sıfır ek tasarruf** çıktı; kazanç veren başka bir
örnekle değiştirilmediler. Her adımın seçilen uzmanı, üç projeksiyonu,
paket isabeti ve okuma/kopya sayacı iki politika simülasyonuyla aynıydı.
64 native çıktı (2 istek × 16 adım × 2 kol) bağımsız yoğun W6 referansına
göre en çok **1,1921×10⁻⁷** farklı; aynı girdi için native kollar bit
düzeyinde aynı. Aktif olmayan uzmanların ağırlıkları hesap için yüklenmedi.
SSD sütunu native doğrudan paket baytıdır; oturum açılış doğrulamasındaki
süreç okumaları ayrı kaydedildi. Burada hız veya perplexity ölçülmedi.
[Önceki pozitif blok kontrolü](MIXTRAL_CENSORED_TRACE.md) ile birleştirilip
ortalama model hızı türetilemez.

### Kaynak ve tekrar

Veri kartları iki grubu “train” diye adlandırıyor; bu deney hiçbir model
eğitmedi. Özgün kayıtlar 2024 tarihlidir. [Yayımcının tüketici kodu](https://github.com/marsggbo/offloadMoE/blob/7516ec6b8c4a286ead5d6150c39f908a5c84c103/notebooks/gen_predictor_pattern.py)
bu iki veri adını açıkça kullanır ve tahminleri farklı veri adlarına yazar.
[Resmî model yapılandırması](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/blob/602298b38fe326f77cfaa480a57cd0494aaf3bfb/config.json)
EOS=2 ve top-2/8, 32 katmanı doğrular; özgün yakalamanın checkpoint
revision'ı veya rastgelelik tohumu verilmediği için bunları çıkarsamadık.
Bu sonuçları yeniden üretmek için kaynak metinlerini veya model
ağırlıklarını Git'e koymak gerekmez.

Kaynak ve kanıt kökü: Ubuntu `/home/ilkergalipatak/harpq-decode-routes.qeKTeb`.
Makbuzlar: `decode.json` SHA-256
`a759ad89a218571c857d8cd3eb0c22c351110f51c4675dcdadfc2e52f003d1cd`;
`native/receipt.json` SHA-256
`855ab338fc5fd92b551b9ed59c76092e41133bd3bb8e0493e154609f060829f7`.
Ön kayıt `deff6e2`, bütün iz `49a0dc2`, native koşular `beac5fc`.
Mac CPU kontrolü ve Ubuntu'da 561 Python testi geçti. Üstte bağlantısı
verilen iki sabit revizyondaki `data/train-NNNNN-of-MMMMM.parquet`
dosyaları sırasıyla `sources/xsum-0.parquet`…`xsum-3.parquet` ve
`sources/wmt16-0.parquet` adlarıyla saklandı; okuyucu her SHA'yı denetler.

```sh
R=/home/ilkergalipatak/harpq-decode-routes.qeKTeb
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$R/replay"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$PY" scripts/mixtral_decode_trace.py "$R/sources" "$R/decode-replay.json"
"$PY" scripts/replay_mixtral_decode.py run "$R/decode-replay.json" \
  /home/ilkergalipatak/harpq-lazy.6CbcVf/packages \
  /home/ilkergalipatak/harpq-signal.UUfSZJ/mixtral-metadata \
  /home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda/native/cuda/libharpq_torch_projection.so \
  "$R/native-replay"
```

**Karar:** tek örnekteki %47 blok gecikmesini hizmet hızına çevirmiyoruz.
Sıradaki yararlı ayrım, sabit toplam bellekte hangi katman ve uzmanların
yer tutmayı hak ettiği: XSum ile yerleşimi seçip WMT16'da (ve tersi
yönde) hiç değiştirmeden, aynı bütçeli sabit sıcak-uzman kontrolüne karşı
sınamak. Bu da gerçek Mixtral ağırlıklarıyla tam model kalite/gecikme
ölçümünün yerine geçmez.
