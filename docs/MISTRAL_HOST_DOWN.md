# Can a compact RAM dot replace the 32 large-budget Mistral down uploads?

Protocol fixed before collecting host-dot timings. No extra checkpoints,
new quantizer, policy tuning, or model-family promotion. This is a batch-1
boundary experiment, not language quality or full-model decode throughput.

Use the same two 12-ID requests, frozen 28 W6 + 4 W8 down projections and
large row/scan policy as [the residency study](MISTRAL_ROW_RESIDENCY.md).
Capture all 32 actual FP32 inputs and outputs at each forwarded position
and verify the logits and page choices against the archived packed witness.
Keep other activations and KV on GPU. Admission from sealed HQRA must verify
the complete planned prefix. Only its private warm RAM representation changes;
no expanded dense weight cache, extra resident weight bytes, disk format or
activation quantization. Time repacking separately.

Compare one complete 32-layer sweep at a time, starting with input on GPU
and ending with result ready on GPU. Include D2H, host dot, tiny return H2D
and synchronization. Controls use the original compact CUDA kernel with
(a) normal pageable RAM → pinned staging → CUDA and (b) already-pinned RAM
→ CUDA. Hold all 32 matrices in their respective representation to avoid
timing a hot single matrix. Two isolated runs per arm, reverse arm order;
same two warm-up sweeps per client followed by all 12 positions on each
panel. Report mean and p95 of sweep wall time and physical payload totals;
an observed p95 of a small fixed panel is descriptive. Eight CPU threads,
4 GiB no-swap guest cgroup, one physical RTX 4090. Each CPU result must
be finite with relative L2 ≤ 1e−5 and max abs ≤ 2e−4 × max(1, max abs
reference); original GPU paths must reproduce the captured bits. Proceed
to a full-model timing only if the warm host arm is ≥10% faster in both
mean and p95 than the staged path on both panels, and no slower on either
metric than the ready-pinned control. Keep comparison order visible.

Full-model follow-up, fixed before measuring. Compare the large row/scan
GPU control with host down under identical 4 GiB / zero-swap cgroups,
2 GiB retained host pool, 3264 MiB GPU allocator limit, eight CPU threads,
same panels and reversed process order. Cold token uses ordinary GPU
admission; repack into the *existing* down RAM slot. Warm hits transfer
only FP32 dot operands. Compare positions 4–11 (as in prior residency
study), region/file bytes, actual GPU/RAM pool lengths, vocabulary argmax,
max logit error, and identical ordered vs unordered selected-page sets.
Require unchanged argmax, max abs logit error ≤2e−4, unchanged selected
sets, and ≥10% warm mean/p95 savings on *both* texts for the narrow
same-budget gate. Report bitwise or ranking differences even if tolerated.
This does not replace independent text or the external Q4 comparator.

## Sonuç — büyük bütçe, tek GPU 0

WSL2 Ubuntu, ext4, RTX 4090 (SM89, Windows sürücü 610.88), PyTorch
2.7.1+cu126, Threadripper PRO 9955WX. GCC 15.2, C++17,
`-O3 -march=native -fopenmp -fPIC -shared`, AVX-512F/BW + F16C. RAM
gösterimi aynı FP16 ölçekler ile W6 için 64 işaretli katsayı/48 B, W8
için 64/64 B; yeni bir kuantizer değil. CUDA yolunun/diske yazılan
paketlerin biçimi değişmedi. CPU toplama sırası CUDA ile bit eşdeğer değil.

| 32 down, izole · ortalama / p95 (ms) | WikiText | Shakespeare |
|---|---:|---:|
| Normal RAM → pinned → GPU, CUDA GEMV | 135,58 / 145,44 | 137,72 / 147,61 |
| Hazır pinned RAM → GPU, aynı CUDA GEMV | 60,47 / 62,10 | 60,35 / 62,31 |
| GPU girdi → RAM dot → GPU çıktı | **36,89 / 40,90** | **36,38 / 40,98** |

24 tam-model tanık adımı, 768 katman/girdi çifti. Altı izole istemcide
toplam 144 ölçülen ve 12 ısınma taraması. Her taramada aynı **1.497.366.528 B**
kalıcı ağırlık. CPU yolunda down başına ağırlık kopyası yok; 32 down toplamı
1.835.008 B D2H + 524.288 B H2D. RAM'e kabulde doğrulanan çerçeveler her
istemcide 1.510.473.728 B. Host düzenine ilk paketleme 395–448 ms; normal
RAM kopyası 170–173 ms. Yakalanmış CUDA sonucuna göre host maksimum bağıl
L2 5,67e−7, mutlak hata 6,11e−5. CUDA kontrolleri her katmanda bit eşit.

| **Tam model**, sıcak · ortalama / p95 (ms/token) | WikiText | Shakespeare |
|---|---:|---:|
| Eşlenmiş GPU kontrolü | 361,30 / 376,69 | 359,33 / 371,01 |
| Aynı RAM yuvalarında CPU down | **283,02 / 297,88** | **277,58 / 286,62** |
| Ortalama / p95 azalması | %21,66 / %20,92 | %22,75 / %22,75 |

Dört istemci, toplam 96 ileri geçiş, batch 1, canlı GPU KV. Her panel ve
yolun sıcak özetinde iki sıra × sekiz konum; bağımsız 16 metin değildir.
İki sıranın ayrı ortalamaları da aynı yönde. İlk konum daha pahalı:
WikiText 8,25 → 8,56 s; Shakespeare 8,21 → 8,58 s. Bunlar süreç açılışı
dahil servis TTFT'si değil. İlk konumdaki ek süre / sıcak ortalama tasarrufu
yaklaşık 4–5 sonraki konum; başka uzunluklarda ölçülmüş amortisman değil.

Her sıcak konumda paket + embedding dosya okuması **469.770.240 B** olarak
kaldı (448 MiB sıralı residual + 8 KiB girdi); bu NVMe denetleyici sayacı
değildir. İzlenen ağırlık/sayfa/embedding/down-çıktısı H2D toplamı
**2.195.070.976 → 698.228.736 B/token**, yeni down aktivasyonu D2H
1.835.008 B. Bunlar tüm PyTorch işlemlerinin profiler sayaçları değil.
Kalıcı host/GPU havuzları eşit; her dört istemcide GPU rezerve zirvesi
3.168 MiB. Host cgroup zirvesi GPU kolunda 3.572–3.856 MiB, host kolunda
3.573–3.575 MiB; swap ve OOM sıfır.

İki tekrar birbirini birebir üretti. Kontrol eski sıralama ve FP32
logitlerini aynen verdi. Host kolunda **24/24 argmax ve 768/768 sayfa
kümesi aynı**; WikiText'te 7/384, Shakespeare'de 11/384 konum-katmanda
aynı küme içinde sayfa sırası değişti. Maksimum logit farkı 8,64e−6 /
2,15e−5. Sabit girdili küçük panelde davranış eşleşmesi; bağımsız dil
kalitesi veya serbest üretim eşdeğerliği değil.

**Karar:** Büyük bütçenin ön kayıtlı iç karşılaştırması geçti. Küçük
bütçeye genelleme yok. Önceki aynı host tavanlı Q4_K_M 23-GPU-katman
kontrolü 31 ms/token civarında; bu yol hâlâ yaklaşık dokuz kat daha yavaş.
GPU bellek tüketimleri birebir eşit değil. WikiText dış kalite kapısı
açık; yeni aileye geçilmedi. Sıradaki dar deney: aynı sayfa seçimleri,
aynı RAM ve aynı I/O ile 32 sıralı residual okumanın, sayfa doğrulamanın
ve H2D'nin ayrı maliyetini ölç; mümkünse sıra başına doğrulanmış geniş
bölgeleri yeniden kullanmayı eşit bütçeli sıralı kontrolle karşılaştır.
Kriptografik doğrulamayı kapatmak veya daha az doğrulanmış veriyi eşit
sonuç gibi sunmak kabul edilmeyecek.

## Yeniden oynatma

WSL özel kökü `qhost.TyC18z`, Mac küçük kayıt kopyası
`build/qhost-TyC18z`. Üç çalıştırıcı: `launch_qcompact.py capture-down`,
`bash scripts/launch_qhost_wsl.sh`, `launch_qcompact.py host-full`.
Kaynak SHA-256'ları önceki deneye sabit. Gerçek aktivasyon arşivleri
yalnız WSL'de kaldı. Denetim için sadece skorlar ve makbuzlar gerekli:

```sh
root=build/qhost-TyC18z
old=build/qresident-8FKVGf/0-large-row-scan
for tag in 0-staged 0-host 0-pinned 1-pinned 1-host 1-staged full-0-gpu full-0-host full-1-host full-1-gpu; do
  shasum -a 256 "$root/$tag/result.json"
done | cut -c1-64 | PYTHONPATH=src:scripts xargs python3 scripts/audit_qhost.py "$root" "$old" | shasum -a 256
```

Beklenen ortak WSL/Mac denetimi:
`84a2cf68e47c1e1b265ebfc042dcd11d403fc31456f69c663aca47ab4a1a1172`.
GPU 0 doluyken iki kabul denemesi hesap yapmadan reddedildi; koşan işe
müdahale edilmedi. Yalnız boş kart kontrollerini geçen işler sayıldı.
WSL CUDA etkin Python 904/904; Mac Python 879 geçti + 25 platform atlaması,
native 13 geçti + 20 platform atlaması.
