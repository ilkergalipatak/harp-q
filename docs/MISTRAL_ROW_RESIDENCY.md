# Mistral: embedding yerine zorunlu projeksiyonları GPU'da tutmak

Ön kayıt: [önceki doğrulanmış saat](MISTRAL_PACKED_PAGE_CLOCK.md), aynı
model/kanal düzeni/472 sayfalı dinamik kalite politikası, iki metnin aynı
12 ID'si ve canlı KV. Ek indirme yok. Önceki 384/768 MiB host sayaçları ile
yeni süreler kazanç hesabında eşleştirilmez.

- Her iki yerleşim için aynı 4 GiB host cgroup, swap=0, **2.048 MiB**
  kalıcı projeksiyon RAM kotası. Birinci/ikinci GPU koşulu için PyTorch
  allocator tavanı 1.728/3.264 MiB; sabit embedding ile GPU projeksiyon
  kotası 512/2.048 MiB. Host cgroup zirvesi, CUDA ayrılmış ve rezerve
  zirveleri ayrıca ölçülür; eşit tavan eşit fiili tüketim değildir.
- Kontrol: embedding FP32 GPU'da (500 MiB); up düzeltmeleri yalnız
  seçilen sayfalardan. Aday: aynı BF16 kaynaktan geçerli token için
  doğrulanmış tek 8.192 B satır, O_DIRECT → RAM → GPU BF16 → FP32.
  GPU projeksiyon kotasına 496 MiB aktarılır; 4 MiB pay bırakılır.
  İki durumda head ve normlar aynı. Adayın sıralı kontrolü aynı
  sayfaları hesaplar, fakat düzeltme dosyasını bitişik okur.
- Bağımsız yeni süreçlerde bir sıra ve tersi, ikinci turda panel sırası
  da ters. Soğuk ilk dört konum ayrı, sıcak 4..11; batch=1. Her iki
  bütçe/panelde talep yolu kontrolüne göre ortalama ve p95 en az %10
  düşecek mi? Ayrıca eşit yerleşimli sıralı kontrolü her iki metrikte
  geçiyor mu? 8 benzersiz sıcak konum/panel, tanımlayıcı sistem pilotu.
- İlk tokenda tüm yerleşimler boş; tüm çağrılarda gerçek dosya/H2D
  sayacı talep ve tahsis tablosuyla eşleşmeli. Yeni yolların her skoru,
  argmax'ı ve 472'lik tüm sıraları önceki paketli tanıkla bit bit aynı
  olmalı. Yerleşim ek taşıma, eksik çıktı, OOM veya farklı matematikle
  kazanamaz. Soğuk ve sıcak baytlar ayrıdır. Süreler NVIDIA'ya aittir.

**Ayrı, açıklayıcı kontroller.** İlk yerleşim kayıtları görüldükten sonra,
ek kontrol saatleri alınmadan tanımlandı. Önceki b6000 Q4_K_M istemcisi
ve dosyası aynı; GPU'ya 11/23 katman, mmap ve sekiz CPU işçisi. Yalnız
deneyin özel tek-linkli, tam SHA-256 ile doğrulanan kopyasına her istemci
öncesi DONTNEED, mincore ile sıfır resident guest sayfası zorunlu; sistem
geneli cache'e dokunulmaz. 4 GiB cgroup/sıfır swap içerisinde gerçek zirve,
çocuğun giriş blokları ve süreç süresi ayrıca alınır. Bunlar yalnız ileri
geçiş süresi değildir. Disk denetleyicisi/Windows cache'inin soğukluğu
veya llama.cpp için PyTorch allocator tavanı iddia edilmez.

GPU aktarım tanısında yeni 4090 istemcisi tam-model yerleşiminin sıcak
kopya boyutlarını ve sırasını kullanır; dört önceden hazırlanmış pinned
kaynak ve tek hazır cihaz hedefi, iki ısınma, 12 dönüşümlü tekrar. Disk,
toplama, GEMV, KV ve logit hesabı yok. Ölçüt süreç duvar saati ve CUDA
event süresidir. Sadece zorunlu projeksiyonları kopyalayan kontrol,
düzeltme maliyetini tamamen sıfır sayar. Ölçülen en hızlı aktarım oranı
donanımın teorik bant genişliği veya genel bir alt sınır değildir.

## Sonuç: büyük bütçede taban SSD okuması sıfır, uçtan uca hız kapısı açık

Mistral-7B-v0.1, 32 blok, batch=1, RTX 4090 GPU 0, WSL2 Ubuntu/ext4,
Windows sürücü 610.88, PyTorch 2.7.1+cu126, SM89. 12 ayrı işçide
**288 tam ileri geçiş**: her birinde 32.000 logit (FP32 bitleri), 32
katmandaki 472'şer sayfanın sırası ve argmax önceki yoğun-doğrulanmış
paketli tanıkla eşleşti. Bu, yeni bir dil kalitesi sonucu değil.

| GPU koşulu · embedding ve erişim | WikiText ort. / p95 ms | Shakespeare ort. / p95 ms | Dosya B/token | Ağırlık H2D B/token | GPU rezerve zirve MiB | Host cgroup zirve MiB |
|---|---:|---:|---:|---:|---:|---:|
| Küçük · tam + seyrek | 3.556 / 3.693 | 3.653 / 3.705 | 2.227.437.568 | 4.323.409.920 | 1.638 | 3.566 |
| Küçük · satır + seyrek | 3.314 / 3.441 | 3.392 / 3.440 | 1.697.128.448 | 3.803.717.632 | 1.634 | 3.573 |
| Küçük · satır + sıralı | 1.423 / 1.465 | 1.241 / 1.466 | 2.105.024.512 | 3.803.717.632 | 1.634 | 3.566 |
| Büyük · tam + seyrek | 2.752 / 2.894 | 2.823 / 2.882 | 606.076.928 | 2.740.060.160 | 3.148 | 3.594 |
| Büyük · satır + seyrek | 2.380 / 2.496 | 2.469 / 2.527 | 61.874.176 | 2.195.070.976 | 3.168 | 3.589 |
| Büyük · satır + sıralı | 358 / 416 | 351 / 360 | 469.770.240 | 2.195.070.976 | 3.168 | 3.591 |

Zirveler iki tekrardan büyük olanı; CUDA sütunu PyTorch allocator'ı,
cihaz toplamı değil. Tüm 12 koşuda OOM=0. İlk adım 8,5–10,2 s (kurulum
hariç); tablodaki saatler panel başına aynı sekiz sıcak konumun iki
tekrarıdır, 16 bağımsız istek değildir. Küçük bütçedeki sıralı Shakespeare
tekrarları 1.432 ve 1.050 ms; bu değişkenliği p95 veya bir evrene hız
iddiasıyla örtmüyoruz.

**Yalnız embedding yerleşimini değiştirince:** küçük koşulda talep yolunun
ortalama/p95 kazancı yaklaşık %7, iki panelde de %10 kapısının altında.
Büyük koşulda iki ölçüt de iki panelde %10'u geçti. 171 projeksiyon GPU'da,
53 RAM'de: önceki tam-embedding kolunun 544.210.944 zorunlu dosya
baytı artık okunmuyor. Sıcak seyrek dosya trafiği yalnız 61.865.984 B
up düzeltmesi + 8.192 B embedding. İlk istekte bu projeksiyonlar da
dosyadan gelmiştir. İki bütçede de sıralı yol aynı kararları çok daha hızlı
uyguladı. **Her iki bütçeyi ve sıralı kontrolü isteyen genel hipotez geçmedi.**

## Soğuk dış kontrol ve CPU–GPU taşıma sınaması

Özdeş Q4_K_M istemcisi/GGUF ve 24 giriş. Dört başlangıçta da guest'te
resident **0 / 1.066.514** dosya sayfası, gerçek host zirvesi her defasında
4.096 MiB, swap ve OOM sıfır. İlk dosya ısısı değişmesine rağmen önceki
sıcak-dosya kontrolüyle aynı token tahminleri. Ortalama/p95 ms:

| llama.cpp | WikiText | Shakespeare | GPU model tamponu |
|---|---:|---:|---:|
| 11 GPU katmanı | 59,35 / 60,35 | 59,32 / 59,99 | 1.395,62 MiB |
| 23 GPU katmanı | 31,31 / 31,86 | 31,00 / 31,67 | 2.861,88 MiB |

Bu süreçlerin model açma, iki panel ve kapatma dahil süreleri toplam
4,18–5,55 s/işçi. Tek-token TTFT değildir; HARP'ta da servis TTFT'si
ölçülmedi. Host tavanı gerçekten aynı, fiili kullanım ve CPU/GPU iş
dağılımları farklı; GGUF için eşit toplam istemci VRAM'i kanıtlanmadı.

| Hazır pinned kaynak, medyan duvar saati | Küçük | Büyük |
|---|---:|---:|
| Yalnız zorunlu projeksiyon H2D | 139,76 ms · 123 kopya | 79,67 ms · 53 kopya |
| Embedding ve sayfalar da dahil | 142,14 ms · 156 kopya | 82,04 ms · 86 kopya |

Ortada disk veya çarpım yokken bile kopyalar ~26,8 GB/s. En hızlı
ölçülen hazır kaynak hızını alıp bütün diğer işi bedava saysak, **rakibin
ortalamasına eşit** süreye sığmak için küçükte yaklaşık **2,15 GB**,
büyükte **1,29–1,30 GB** zorunlu H2D/token daha kaldırılmalı. Çıkarım
bu iki geometri ve ölçülen hızlara koşullu; cihazın teorik sınırı değil.

**Sıradaki karar:** büyükte RAM'de kalan 32 down matrisi 1.497.366.528
B/token taşınıyor. İlk aday, bu HQRA W6/W8 ağırlıkların sıkıştırılmış
RAM'de hesaplanması; yalnız girdinin bir kopyası ile küçük çıktı taşınır,
ana aktivasyonlar ve KV GPU'da kalır. Ağırlık taşıma ortadan kalksa bile
CPU dot ve senkronizasyonu gerçek GPU yolundan hızlı olmalı: izole
karşılaştırma geçmeden tüm modele eklenmeyecek. Küçükte RAM'deki **bütün**
projeksiyon yükü 2.123.366.400 B; aynı müdahalenin tek başına yetmesi
beklenmez. Seyrek dosya istekleri ayrıca büyük bir sorun; yalnız onları
hızlandırarak bu ölçülmüş H2D açığı kapatılamaz. Yeni model ailesi açılmadı.

## Tekrar ve kanıt

WSL alanı `qresident.8FKVGf`; orijinal iki shard dışında yeni indirme
yok. Özel cold GGUF (4.368.439.488 B) mevcut dosyanın deney alanındaki
doğrulanmış kopyasıdır. Kaynak ve ağırlık arşivleri/ham skorlar Git'te yok.
`$prev` önceki qcompact alanı, diğer yollar [önceki deneydeki](MISTRAL_PACKED_PAGE_CLOCK.md)
gibi. `rows.sha` mevcut raw BF16 dosyasından `qresident.catalog` ile
üretilebilir (32.000 satır, 8.192 B; beklenen SHA: `qresident.INDEX`).

```sh
cd "$study/src"
export PYTHONPATH="$PWD/src:$PWD/scripts"
kernel="$prev/build/native/cuda/libharpq_anchor_fused.so"
"$py" -c 'from harpq.qresident import catalog,ROWS,WIDTH,PARENT,INDEX; from hashlib import sha256; import sys
with open(sys.argv[1],"rb") as f: hashes=catalog(f,ROWS,WIDTH,PARENT)
if sha256(hashes).hexdigest()!=INDEX: raise ValueError("unexpected embedding table")
with open(sys.argv[2],"xb") as f: f.write(hashes)' "$shared/model.embed_tokens.weight" "$study/rows.sha"
"$py" scripts/launch_qcompact.py residency "$r" "$study" "$swap" "$lang" "$anchor/packs" "$shared" "$crc" "$kernel"
bash scripts/finish_qresident_wsl.sh "$r" "$study" "$prev" "$swap" "$assets" "$py"
"$py" scripts/qresident_dma.py "$anchor" "$swap" "$study/dma.json"
mapfile -t pins < <(cut -c1-64 docs/evidence/mistral-row-residency.sha256)
"$py" scripts/audit_qresident.py "$study" "$prev" "$swap" "$anchor" "${pins[@]}"
"$py" scripts/audit_qresident_cost.py "$study" "$prev" "$swap" "$anchor" \
  37858840b0e1b618d2531f1486c451695c57b7e8635754117d513489ab14e0ce \
  86a73fc8edbea5cf0e1f0fc53d596776020af34371b5cfcc2bc9f0779237c340
```

Mac/WSL'de birebir aynı: ana denetim
`9c09e23133be5ea646078868d39fd7ef4a874816b9d3a956f43325f3f04fe425`;
soğuk kontrol/DMA `a40c6f991ef4c7c7a4b1a0ad3c12d077926b9f08d7d2bd35fbe3db77a9436a47`.
WSL 901/901 Python; Mac 876 geçti + 25 platform atlaması, native
13 geçti + 20 açık atlama. Mac duvar süresi GPU kanıtı değildir.
