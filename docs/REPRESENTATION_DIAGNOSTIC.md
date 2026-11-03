# C2 — Sabit kod seviyeleri ve prefix hedefi tanısı

Tarih: 2026-11-03. Durum: **TAMAMLANDI; önceden belirlenen kalite kapısı FAIL.**

Deney ve doğruluk kontrolleri geçerli; üç adayın hiçbiri bütün kalite koşullarını birlikte
sağlamadı. Eşik, örneklem, seed, fit bütçesi veya adaylar sonuç görüldükten sonra değiştirilmedi.
Bu, HARP-Q'nun SSD→sınırlı RAM→sınırlı GPU fikrinin çürütülmesi değildir; yalnızca bu sabit
yerel temsil deneyinin sonucu. Yeni varsayılan/format veya otomatik ek tarama yoktur.

## Ne ölçüldü?

Sözleşme: `SPEC_REPRESENTATION_DIAGNOSTIC.md`. TinyLlama-1.1B'nin blok0/10/21'inden
q/k/v/o/gate/up/down olmak üzere21 sabit projeksiyon; dört koşul ve prefix1/2.
Model revision `59f6f375b26bde864a6ca194a9a3044570490064`, WikiText-2-raw revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. Yeni indirme yok.

- A05: `{-2,-1,0,1}`, λ=.05; mevcut B1/C1 kontrolü.
- A10: aynı seviyeler, λ=1.
- S05: `{-1.5,-.5,.5,1.5}`, λ=.05.
- S10: dengeli seviyeler, λ=1.

Mevcut seed20261103,65.536 train token ikinci momentleri kullanıldı; dört koşulun84 çifti
ve63 W4 referansı probe öncesi donduruldu. A05'in21/21 gerçek matriste kod/ölçek ve FP32
prefix çıktıları B1 ile bit düzeyinde aynı. Tile128×128, group128, FP16 ölçekler, iki başlangıç,
başlangıç başına sekiz güncelleme; yalnız iki sayısal aşama. Üretim dört-aşamalı format değişmedi.

Probe: üç B1 kalibrasyon örnekleminin birleşimi ve C1 blok0–3 dışlandı; seed20261106 ile
64 ayrı512-token train bloğu seçildi. RTX4090 öğretmeninde32.768 token işlendi; her seçilen
projeksiyonda tüm akıştan256 sabit eşit aralıklı girdi satırı saklandı. **Hata ölçümünün örnek
sayısı256 satır/projeksiyondur,32.768 değildir.** Kalibrasyon/probe çakışması yok; bu bir
yayın test kümesi veya modelin pretraining sırasında görmediği veri iddiası değildir.

Öğretmen dense FP16 CUDA, batch1/context512, eager attention, use_cache=False, TF32 kapalı.
Yerel hata hesabı Linux CPU'da NumPy FP64: `mean((X(Q-W)^T)^2)/mean((XW^T)^2)`.
Adaylar referans FP32 decode, W4 referansları B1'in gerçek FP16 replay değerleridir; bu sayısal
fark açıkça kayıtlıdır. Bütün231 satır (168 aday +63 referans),84 fit izi, işaretli ağırlık
hataları, tam/diagonal oranları, gerçekleşen kod/tekil toplam histogramları, ölçek oranları
ve endpoint kullanım oranları `results/results.json` içinde korunur. Endpoint kullanımı
clipping sayısı değildir. GPTQ/grid-RTN yeniden fit edilmedi; simetrik RTN hazırlama sırasında
eski tarifle yeniden oluşturulup probe öncesi donduruldu.

## Karar ve temel bulgular

Tablodaki G değerleri,21 matrisin **A05'e göre yerel çıktı hata oranının geometrik ortalaması**;
küçük iyidir. PPL oranı veya model doğruluğu değildir. Kapı: G1≤.90, G2≤.95 ve her iki
prefix'teki her matris oranı≤1.05. Oranlar tam hassasiyetle sınandı, tablolar yuvarlatıldı.

| Koşul | G1 | G2 | En kötü p1 | En kötü p2 | >1.05 matris sayısı p1/p2 | Karar |
|---|---:|---:|---:|---:|---:|---|
| A05 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0/0 | Kontrol |
| A10 | 0.712965 | 1.489044 | 0.807730 | 1.839843 | 0/20 | FAIL |
| S05 | 1.019095 | 0.590801 | 6.725090 | 1.453860 | 8/1 | FAIL |
| S10 | 0.619749 | 0.933420 | 2.563668 | 3.282486 | 1/4 | FAIL |

A10 p1 ortalamasını iyileştirirken p2'yi bozuyor. S05 p2 ortalamasında güçlü bir azalma
gösteriyor fakat p1 hedefini ve matris-bazlı korumayı kaçırıyor. S10 iki ortalama eşiği de
geçiyor; buna rağmen blok0 v_proj p1 oranı2.563668 ve blok0 k_proj p2 oranı3.282486 olduğu
için başarısız. Bu kötü matrisler çıkarılmadı; matris başına farklı aday seçilmedi.

Tanısal gözlem:21 matrisin p2 pozitif/negatif ağırlık-MSE oranı medyanı A05'te2.448749,
A10'da3.077293, S05'te.872287, S10'da.961834. Medyan `(Q-W)` sırasıyla
−3.638780e−4, −5.045990e−4, +1.753380e−5, +5.652998e−6. Dengeli seviyeler bu örneklemde
işaret asimetrisini azaltıyor; bu gözlem tek başına nedensellik, yararlı2-bit dil modeli,
genelleme veya full-model PPL iyileşmesi kanıtı değil. Fit prosedürü sabit bütçeli, global
optimum değil; grid ve fit davranışının etkilerini tümüyle ayırmıyor.

W4 referanslarının A05 p2'ye göre geometrik hata oranları: simetrik RTN4 **.930821**,
grid-RTN4 **.722223**, GPTQ4 **.234108**. GPTQ4 bu21 matrisin tamamında A05 p2'den daha düşük
yerel hata veriyor (en yüksek oran .403470). Bunlar aynı256 girdinin yerel karşılaştırması;
p1 için eşit-bit rakip veya eşit fiziksel-byte/kernel maliyeti kıyası değildir.

## Bütün matrisler: aday/A05 hata oranları

`q/k/v/o` self_attn, `gate/up/down` mlp projeksiyonlarıdır. İsimler ham sonuçlarda tamdır.

| Blok/projeksiyon | A10 p1 | A10 p2 | S05 p1 | S05 p2 | S10 p1 | S10 p2 |
|---|---:|---:|---:|---:|---:|---:|
| 0/q | .579335 | 1.801716 | 1.232331 | .806438 | .470070 | 1.829124 |
| 0/k | .636879 | 1.839843 | 1.149671 | 1.453860 | .413712 | 3.282486 |
| 0/v | .704195 | .934761 | 6.725090 | .363277 | 2.563668 | 1.197273 |
| 0/o | .648119 | 1.595078 | 1.126874 | .521255 | .557416 | .729165 |
| 0/gate | .758602 | 1.470743 | 1.283747 | .621417 | .671213 | .821919 |
| 0/up | .758400 | 1.449472 | 1.038034 | .557920 | .645960 | .800143 |
| 0/down | .754208 | 1.532177 | .780762 | .589180 | .585965 | 1.025081 |
| 10/q | .670298 | 1.467364 | .734273 | .568098 | .446875 | .806935 |
| 10/k | .711638 | 1.567443 | .889251 | .548306 | .539510 | .772772 |
| 10/v | .767870 | 1.326837 | 1.462064 | .522521 | .887471 | .889851 |
| 10/o | .642268 | 1.477151 | .679292 | .545646 | .498347 | .703966 |
| 10/gate | .753347 | 1.554337 | .772497 | .560427 | .597887 | .785145 |
| 10/up | .734506 | 1.497959 | .776430 | .563840 | .585255 | .779741 |
| 10/down | .731628 | 1.479718 | .776266 | .565037 | .580990 | .793505 |
| 21/q | .761902 | 1.521074 | .859132 | .654599 | .537459 | .936117 |
| 21/k | .807730 | 1.560045 | .944564 | .631195 | .573934 | .778171 |
| 21/v | .726151 | 1.413976 | 1.069373 | .561635 | .713671 | .828767 |
| 21/o | .616559 | 1.512562 | .623345 | .510455 | .447867 | .686415 |
| 21/gate | .764867 | 1.556412 | .773068 | .562250 | .609983 | .850455 |
| 21/up | .781112 | 1.583751 | .751137 | .559252 | .596107 | .841584 |
| 21/down | .716832 | 1.363342 | 1.404190 | .592076 | .789214 | 1.183092 |

| Blok/projeksiyon | RTN4/A05 p2 | grid-RTN4/A05 p2 | GPTQ4/A05 p2 |
|---|---:|---:|---:|
| 0/q | 2.287977 | 2.554289 | .169458 |
| 0/k | 1.571648 | 2.950283 | .189979 |
| 0/v | 1.780415 | 1.625198 | .149067 |
| 0/o | .874963 | .585087 | .053653 |
| 0/gate | .879232 | .626933 | .232311 |
| 0/up | .897906 | .653645 | .242876 |
| 0/down | .818691 | .585100 | .266340 |
| 10/q | .996532 | .699763 | .238420 |
| 10/k | .923115 | .628120 | .212006 |
| 10/v | .945660 | .733542 | .249691 |
| 10/o | .750838 | .550648 | .218216 |
| 10/gate | .743812 | .539797 | .316612 |
| 10/up | .759384 | .551003 | .323390 |
| 10/down | .768534 | .557681 | .403470 |
| 21/q | .812284 | .540392 | .272058 |
| 21/k | .756125 | .528119 | .259707 |
| 21/v | .839298 | .624899 | .321263 |
| 21/o | .730439 | .542458 | .190748 |
| 21/gate | .725949 | .518761 | .327236 |
| 21/up | .714118 | .514714 | .324394 |
| 21/down | 1.107458 | .823814 | .282922 |

## Ortam ve doğrulama

RTX4090 (24564MiB raporlanan VRAM), sürücü580.178.04, Ubuntu24.04/kernel6.11.0-28,
ext4, Ryzen9 7950X. Python3.12.3, torch2.7.1+cu126/torch CUDA12.6,
transformers4.51.3, NumPy2.3.5; mevcut `requirements/pilot-linux.lock`, `pip check` geçti.
Teacher torch threads8; yerel ölçüm sürecinde `OPENBLAS_NUM_THREADS=8`.
Warm-up/latency ölçüm döngüsü yok; bu bir performans deneyi değil. Aktif KV SSD'ye yazılmadı.

- Son Mac/Linux CPU kapısı: **233 test**, smoke, iki golden kontrolü geçti.
- RTX4090 küçük kolektör kanıtı: **3 test** geçti; örnek sırası/tekrarlanabilirlik,
  değişmeyen ağırlıklar, eksik/çift çağrı, NaN ve hata sonrası hook temizliği.
- Küçük tam21-matris fixture, freeze→231 satır→özet zincirini çalıştırıyor;
  sıfır referans enerji için doğru sonuç UNAVAILABLE, başarı değil.
- Dosya doğrulama koşulunu tersine çeviren ve no-harm koşulunu kaldıran geçici
  mutasyonlar testlerce yakalandı; kod geri alınıp yeniden derlenerek tam testler geçti.
- Linux tüm191 prepared dosyasını ve21 probe NPZ'sini doğruladı. Mac85 prepared metadata
  dosyası/protokolü, kolektör kaydını ve sonuç hash'ini doğruladı; NPZ doğrulaması iddia etmiyor.
- Bağımsız özetler yalnız `verification` etiketi dışında birebir aynı. Mac'te ham enerjilerden
  ayrıca126 aday oranı/geometrik ortalamaları yeniden hesaplandı. Hiçbir matris atılmadı.
- Yeni CUDA kernel/CTest, GPU bellek, SSD throughput, TTFT veya inter-token latency iddiası yok.

## Kaynaklar, kanıt ve yeniden üretim

Linux deney kökü `/home/ilkergalipatak/harpq-representation.rJgnfF`.
Her aşama ayrı temiz kaynak checkout'unda, eski çıktılara yazmadan çalıştı:

| Aşama | Checkout | Tam kaynak commit'i |
|---|---|---|
| Hazırlama | preparation | c16c512bc1919effb2ce1959acd97ddbf33d369d |
| CUDA toplama | collection | a56fb73d008c38550babf8add7b0515122b267a9 |
| Yerel ölçüm | evaluation | 66cc50689f2e71c0fb6b7e647c44c759be5a4052 |
| Bağımsız karar | analysis | 87f7d3dfa650352a44d2a7c77dea83f662c3e8f3 |

SHA-256 kimlikleri:

```text
prepared/catalog.json  4c4becf4721830116fcef353f790be51f698bd931d4ae094d58ec12f4e0de299
prepared/protocol.json f47bbc4af8127f826e812f209676297cfc83a524918574054cb65d69607f6c27
probe/collection.json  f13fb5295946694f053f3bb63f5ec60997ccbe661a04169d581a3c0732a23764
results/results.json   dc2fd90b9f21f5a6572ec3abcadd3e9786773cb569eccb419d6d8649889f85dc
summary-linux.json     dfef163b63773daa27831d82086afd3ca04e456b2aa14bab061505773a1f7ebd
summary-mac.json       1c282c1441341cb9b8bf23fedca54a9c915991f3ab87c7f854a5d52ac2bf26d3
c2-final-evidence.tar.gz a1804c5f594332bb25fbabfbca608f41c2c0f5cba0cdef8f36a0141c0f6402e6
```

Küçük arşiv (~133KiB) JSON/log içerir; ağırlık, pack, NPZ veya aktivasyon yoktur. İki host'ta
hash aynı. Linux kökünde, Mac'te `build/c2-final-evidence.tar.gz`; açılmış Mac aynası
`build/c2-final-evidence.OFMPLG/`. Mac özeti ayrıca Linux'a kopyalandı, yukarıdaki hash doğrulandı;
arşivden sonra üretildiği için arşivin içinde değil. Büyük dosyalar yalnız Linux'ta, Git dışında.

Aşağıdaki komutlar yapılan çalışmanın yeniden üretim tarifidir; mevcut probe/results ve
özet dosyalarının üzerine yazmayı araçlar reddeder. Yeniden çalıştırma için YENİ çıktı adı
ve ilgili tabloda belirtilen temiz kaynak snapshot'ı gerekir. Mevcut deney tekrar çalıştırılmadı.

```sh
C2_RUN=/home/ilkergalipatak/harpq-representation.rJgnfF
C2_PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
C2_PREPARED_HASH=4c4becf4721830116fcef353f790be51f698bd931d4ae094d58ec12f4e0de299
C2_PROBE_HASH=f13fb5295946694f053f3bb63f5ec60997ccbe661a04169d581a3c0732a23764
C2_RESULTS_HASH=dc2fd90b9f21f5a6572ec3abcadd3e9786773cb569eccb419d6d8649889f85dc
# collection/ checkout
PYTHONPATH=src "$C2_PYTHON" scripts/check_representation_cuda.py
PYTHONPATH=src "$C2_PYTHON" scripts/collect_representation_probe.py \
  --prepared "$C2_RUN/prepared/catalog.json" --prepared-sha256 "$C2_PREPARED_HASH" --output "$C2_RUN/probe"
# evaluation/ checkout
OPENBLAS_NUM_THREADS=8 PYTHONPATH=src "$C2_PYTHON" scripts/evaluate_representation.py \
  --prepared "$C2_RUN/prepared/catalog.json" --prepared-sha256 "$C2_PREPARED_HASH" \
  --probe "$C2_RUN/probe/collection.json" --probe-sha256 "$C2_PROBE_HASH" --output "$C2_RUN/results"
# analysis/ checkout; omit --verify-payloads only for the explicit Mac metadata mirror
PYTHONPATH=src "$C2_PYTHON" scripts/summarize_representation.py \
  --prepared "$C2_RUN/prepared/catalog.json" --prepared-sha256 "$C2_PREPARED_HASH" \
  --probe "$C2_RUN/probe/collection.json" --probe-sha256 "$C2_PROBE_HASH" \
  --results "$C2_RUN/results" --results-sha256 "$C2_RESULTS_HASH" \
  --verify-payloads --output "$C2_RUN/summary-linux.json"
```

Loglar: `collection-linux-tests.log`, `collection-cuda-tests.log`, `collect-probe.log`,
`evaluation-linux-tests.log`, `evaluate.log`, `analysis-linux-tests.log`, `summary-linux.log`,
`environment-final.log`; hazırlama ve küçük CUDA red/green logları da arşivde.
Mac: `build/c2-{collection,evaluation,summary}-mac.log`, `build/c2-reader-mutation.log`,
`build/c2-summary-mutation.log`, `build/c2-summary-mac-evidence.log`.

## Ana hedefe dönüş ve sınır

C2 burada kapanır. A10/S05/S10 varsayılan yapılmaz; S-grid v2/native'e sokulmaz; bu veriden
matris başına aday karışımı veya yeni λ/seed araması türetilmez. Yerel fayda, faydalı2-bit
dil modeli veya4-bit GPTQ rekabetçiliği anlamına gelmez; B1'in negatif kalite sonucu geçerlidir.

Sonraki ayrı sistem dilimi: mevcut doğrulanmış v2 temsilini koruyarak **GPU'da kalan aktivasyon
tensoru sınırı**, tensor ömrü/sahipliği, CUDA stream/event bağımlılıkları ve sınırlandırılmış
ağırlık cache'leri ile gerçek modele native çağrı bağlamak. Önce küçük katman/parite kanıtı,
sonra yalnız ihtiyaç duyulan parçaları SSD→RAM→GPU getiren entegrasyon; tam-model yoğun
ağırlık kopyasına düşülmediğini ve tüm bellek kalemlerini ölçmek. Düşük prefix için kalitenin
yeterli olduğu varsayılmamalı; sistem doğruluğu ile temsil kalitesi ayrı kabul kapılarıdır.
Yeni7B/MoE, format değişikliği veya yayın düzeyinde kalite–gecikme üstünlüğü bu tanının
otomatik devamı değildir. Kongrenin fikir-önerisi metni değiştirilmedi.
