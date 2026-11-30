# Dense Mistral: do residual reads, authentication or uploads set the clock?

Fixed before timing. Repeat the large-budget, host-down, full Mistral
row/scan experiment on the same two 12-ID texts. Isolated GPU 0, eight CPU
threads, 4 GiB guest cgroup, zero swap, 3264 MiB PyTorch limit. No new
weights, no disabling SHA-256, CRC32C, or the W4-parent checks. Verify all
FP32 logit bits, page rankings, per-token file/transfer counters and pools
against the previous host-down witness.

Questions: How much warm wall time is spent in 32 aligned 14 MiB reads,
gathering the 472 pages/layer, checking their integrity and submitting the
H2D? How long are their copies on the CUDA stream? Is the act of measuring
itself material? Sample original and traced full forwards in reversed
process and panel order. Summarize 4..11 inclusive, mean/p95 and each
order's mean. Do not sum the CUDA interval into CPU wall; it can overlap.
If traced mean or p95 shifts by >10% vs uninstrumented on a panel, treat
the breakdown as indicative there. Never infer device-media latency from
guest read wall time. For any follow-up, require identical scored bytes
and outputs and ≥10% reduction in *both* warm mean and p95 on both texts;
compare uninstrumented clocks and state cold cost separately.

First intervention: on a warm hit start only the next dense up projection's
contiguous residual read, only if its W4 slot is already resident and its
authenticated W4 parent stripes match that matrix's bound catalog. Use a
single background reader and the *same* existing 14 MiB aligned scratch;
start after the current selection has been copied into the separate pinned
staging buffer. No look-ahead across token/panel boundaries, none on cold
admission, no skipping verification before upload. Compare original vs
look-ahead again in both process orders; check 31 prefetched reads per
warm token, zero cold, and unchanged direct bytes and outputs.

Demand-only control (predeclared after the read breakdown, before its
clock): use a depth-64 Linux native AIO queue (`io_submit/io_getevents`,
not liburing). Submit adjacent selected pages as one extent; do not bridge
gaps. Destination is the existing aligned pinned selection buffer. Account
CQEs, total bytes completed, submissions and peak simultaneous requests;
require exactly 472 pages/layer, physical amplification 1.00, full parent,
SHA and CRC checks before H2D, and the same archived logits/rankings.
Compare to one-layer look-ahead in adjacent processes and reverse the
order. New criterion: demand-only must beat look-ahead by at least 10%
in both mean/p95 on both panels to replace it as the timing candidate.
Report its storage result separately if it misses the wall-time gate.

Post-clock, offline screen only: place the 924 previously train-selected
pages first, keeping original relative order inside the hot and cold
partitions. No use of these texts to construct the permutation. Count
actual exact extents and the fewest attainable at ≤1.2× overread using
the old and new addresses. Do not build new packs unless both panels
reduce exact extents by ≥20%. Separately, the exact queue does not need
the existing 14 MiB scan scratch. Price a hypothetical private retained
selection of 112 pages/layer (32×112×4096 = 14 MiB): previous token's
top-ranked 112, and an equal-capacity demand-filled train-top-112 control.
Use real time order, empty per-panel state and no future IDs. Estimate
only read bytes/extents, never runtime/quality from this replay.

Same-byte ablation, defined separately after comparing QD64 with scan:
is QD64 faster than the existing serial selected-page `read_selected`
under the *same* host-down placement? Use both process/panel orders and
the same warm positions, require identical extents, bytes, all outputs and
≥10% lower warm mean and p95 on both panels. This cannot override the
already measured comparison against look-ahead.

## Sonuç: okuma zamanı ile okuma hacmi ayrı sorunlar

Mistral-7B-v0.1, 32 decoder bloğu, batch 1, gerçek GPU KV. Fiziksel
RTX 4090 #0, sürücü 610.88, PyTorch 2.7.1+cu126, SM89, Threadripper PRO
9955WX, WSL2 Linux 6.6.87.2/ext4. QD64 eklentisi GCC 15.2/C++17 ile
derlendi. 4 GiB/swap=0 cgroup, 2.048 MiB kalıcı host projeksiyon kotası,
3.264 MiB GPU allocator tavanı ve sekiz hesap işçisi. Önden okumada
bunlara ek **bir I/O iş parçacığı**, başka 14 MiB tampon yok. Her tam-model
istemcisi iki farklı sabit metinde, 12 ardışık konumda ilerledi. Sıcak
özetler iki sıra × sekiz konum; istatistiksel olarak bağımsız 16 metin değil.

| Seri scan bileşeni, sıcak ort. ms/token | WikiText | Shakespeare |
|---|---:|---:|
| 32 O_DIRECT okumasının duvar süresi | 77,57 | 78,41 |
| Seçilen 472 sayfa/katmanı pinned alana toplama | 12,98 | 12,74 |
| Üst paket, SHA-256 ve CRC32C doğrulama döngüsü | 53,00 | 53,30 |
| Kopya ve event gönderiminin CPU duvar süresi | 3,65 | 3,79 |
| Diğer: bu aşamalara girmeyen model duvar süresi | 136,80 | 142,46 |
| Ayrı CUDA event süresi (yukarıya **eklenmez**) | 3,56 | 3,76 |

Fence + hazırlık ayrıca ~0,4 ms. Doğrulama sütununda Python çağrıları ve
sayfayı değişmez byte dizisine alma da var; ham SHA hızı değildir. Ayrıntılı
ölçüm açık/kapalı ortalama ve p95: WikiText 284/321 vs 275/284 ms,
Shakespeare 291/337 vs 321/405 ms. **İki panelde de** p95 sapması %10'u
aştı; bileşenler yön gösterir, kesin kritik-yol payları veya iyileşmenin
tek başına sebebi değildir. Kalan 137–142 ms de salt GPU hesabı değildir.

| Tam model eşlenmiş kıyas, sıcak ort. / p95 ms | WikiText | Shakespeare |
|---|---:|---:|
| Seri sıralı okuma (look kontrolü) | 279,88 / 308,12 | 338,17 / 401,87 |
| Bir katman önden sıralı okuma (look adayı) | 210,76 / 295,37 | 198,23 / 208,43 |
| Önden sıralı okuma (queue kontrolü, yeni süreçler) | 199,28 / 213,19 | 203,72 / 234,69 |
| Yalnız seçili sayfalar, native AIO QD64 | 323,68 / 381,26 | 389,99 / 436,68 |

Önden okumada soğuk ilk konumda sıfır, sonrakilerde 31 okuma önden
tamamlanmak üzere planlandı. Sıcak konumlarda bu 31 okumanın ortalama
toplam servis süresi ~75 ms, sonucu teslim alırken toplam bekleme
~0,15 ms. İlk katman senkron kalır. Önceki kontrol ile aynı miktarda,
**448 MiB** residual dosya okuması ve **59 MiB** residual H2D. İki panelde
de ortalama düştü ama WikiText p95 yalnız %4,1 düştü: **ön kayıtlı
iki-panel ≥%10 kapısı geçmedi**. İlk konum kontrol/adayı: WikiText
8,77/8,70 s ve Shakespeare 8,69/8,69 s. Shakespeare seri kontrolünün
sıra ortalamaları 281/395 ms; hız yüzdesi başka iş yüküne taşınamaz.

Doğrudan seçili sayfalarda 32×472 = **15.104 sayfa/token**, 61.865.984 B
residual O_DIRECT ve aynı H2D, okuma büyütmesi 1,00. Böylece **389 MiB
(%86,8) daha az** residual okuması yapıldı. Her sıcak adımın embedding
satırı 8.192 B ekler; zorunlu projeksiyon dosya okuması sıfırdır. Diğer
H2D trafiği ve down aktivasyonu önceki deneye eşit. Her katmanda dönen
başarılı CQE ve nbytes sayıldı; WikiText/Shakespeare'de token başına
ortalama **11.043/11.771 bitişik parça**, 189/201 toplu gönderim,
gözlenen en yüksek eşzamanlı kuyruk derinliği 64. QD64, önden taramanın
gecikmesini yakalayamadı. Bunlar dosyadan dönen baytlar; fiziksel NVMe
medya okuma sayacı, enerji tasarrufu veya host cache'isiz PCIe izi değil.

**Yerleşim elemeleri (çevrimdışı).** Eğitimdeki 924 sıcak sayfayı başa
taşımak WikiText/Shakespeare'de parçaları 11.043→11.012 ve
11.771→11.737'ye düşürüyor: %0,28/%0,29; paketleri yeniden yazmadık.
Sınırlı aralık birleştirmesinde eski yerleşimin ≤1,2× parça alt sınırı
8.509/9.283; bu bile 32 sıralı okuma değil. Boştaki 14 MiB tamponu
varsayımsal son-adım cache'ine çevirmek (önceki top-112/katman) **51,8 /
51,5 MiB** residual okuması ve 10.457/10.930 parça; eşit boyutlu ve
yalnız talep gelince doldurulan statik top-112 **52,0/52,5 MiB**.
Bunlar önceki sayfaları doğrulanmış ve değişmez RAM'de tutmayı varsayan
faturalardır; yeni bir cache'in ölçülmüş gecikmesi değildir.

## Aynı 59 MiB: seri → kuyruk gerçek bir kazanım mı?

| Tam model, sıcak ort. / p95 (ms/token) | WikiText | Shakespeare |
|---|---:|---:|
| Mevcut seçili sayfaları seri `preadv` | 1.893,82 / 2.008,28 | 1.991,41 / 2.052,91 |
| Aynı seçili sayfalar, QD64 | **322,07 / 390,28** | **358,85 / 447,59** |

Bu dar eş-bayt kapısı geçti: ortalamada **5,88× / 5,55×**, p95'te
**5,15× / 4,59×**. Her iki çalıştırma sırası da aynı yönde. Soğuk ilk
konum da 10,14→8,73 s / 9,63→8,68 s. Süreç açılışı dahil TTFT değil.
Bu sonuç önden taramayı veya ~31 ms'lik 23-GPU-katman llama.cpp
Q4_K_M kontrolünü yenmek anlamına gelmiyor; doğruluk/bellek/latency
araştırma kapısı açık. Varsayılan değiştirilmedi.

Toplam dört ikili karşılaştırmada 16 ayrı istemci × 24 = **384 tam
ileri geçiş**. Her konumun tüm 32.000 FP32 logit biti, argmax ve 32×472
sayfanın sırası önceki host-down referansına eşit. Dosya baytları ve
extent sayıları seçili indekslerden tekrar hesaplandı. GPU rezerve zirvesi
tüm istemcilerde 3.168 MiB. Cgroup ve GPU allocator tavanları doğrulandı;
host zirveleri birebir eşit değil. Mac'te hesap tekrarlandı, GPU saati
yalnız WSL ölçümü. Ölçüm dosyaları ve ağırlıklar Git'e eklenmedi.

### Kayıtların doğrulanması

WSL `qscan.vOb9YO`, Mac `build/qscan-vOb9YO`. Önceki referans
`build/qhost-TyC18z/full-0-host`; proje Python ortamında `PYTHONPATH=src:scripts`.
Her satır için `scripts/audit_qscan.py ROOT PREVIOUS [seçenek] H1 H2 H3 H4`;
H1..H4 tablodaki sırada dört alt dizinin `result.json` SHA-256'sıdır.
Çıktıyı satır sonu dahil SHA-256 ile karşılaştır:

| Seçenek | ROOT altındaki iş sırası | Doğrulanmış çıktı SHA-256 |
|---|---|---|
| yok | scan-0-original, scan-0-probe, scan-1-probe, scan-1-original | `32aec8845353fbb3b2eae61550c11e3d2652fb3c4392ab7abb2120e680b23562` |
| --look | look-0-original, look-0-ahead, look-1-ahead, look-1-original | `c0948b49d57caeba6c6c0004c6691a2fef1083e7275729948194d1ab0c517379` |
| --queue | queue-0-ahead, queue-0-exact, queue-1-exact, queue-1-ahead | `02766232ea8009a61d7c3f9f6e5c07ecc1949488e47c0a8f70295723d1192af7` |
| --same | same-0-serial, same-0-exact, same-1-exact, same-1-serial | `7d002d55346a9c6772c1dc9dee650fc2dfc02bc4367dffc27e1ba5809031e399` |

Ek yerleşim elemesi: `scripts/screen_qscan_layout.py PREVIOUS build/qlang-1JZevn/fit/maps.npz`;
çıktı `266e1e16230095b4fe346c130a7813f3938a2b94e629e49efc7ddf21e11904bf`.
Linux AIO istemcisini WSL çalışma dizinine derleme:
`g++ -std=c++17 -O3 -shared -fPIC native/src/leaf_aio_linux.cpp -o "$study/leaf-queue.so"`.
Komutlar `launch_qcompact.py scan-clock|scan-ahead|scan-queue|queue-serial`
ile önceki kotada ve OMP_NUM_THREADS=8 altında çalışır.
