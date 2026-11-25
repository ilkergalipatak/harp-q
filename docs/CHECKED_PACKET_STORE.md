# Paket sonucunu yazarken sonluluk denetimi

**Soru:** GPU'da her paketin sonucunu yazan küçük kopyayı ve durum bitinin
sıfırlanmasını kaldırmak, gerçek Mistral-7B W6 üretimini hızlandırıyor mu?
[Ölçümden önce belirlenen eşik](EXTENT_CLOCKS.md): aynı koşullarda iki ters
sıralı çiftin **her birinde** üç sıcak token aralığının medyanı en az %5
azalmalı. Skorlar, disk/ağırlık H2D, durum D2H, bellek tavanı ve hata
davranışı aynı kalmalı. Kopya sayısındaki azalma tek başına başarı sayılmaz.

Klasik yolda GEMV önce 128 satıra kadar geçici GPU tamponuna yazar;
sonuç aday aşama tamponuna kopyalanır ve ayrı kernel sonluluğu denetler.
İzole deney dalında tek CUDA bloğu her tokenın satırlarını doğru ofsete
yazar; bütün thread'lerin sonluluk sonuçlarını birleştirip durum sözcüğünü
0 veya 1 ile **üzerine yazar**. Böylece paketin ayrı kopyası ve önceki
durumu sıfırlayan işlem kalkar. Dört baytlık durum D2H'si ve aynı paket
için host beklemesi kalır. Girdi denetimi, GEMV aritmetiği, ancak tam
aşama doğrulanınca çıktının yayımlanması ve SSD/RAM/GPU yerleşimi değişmez.

## Sonuç: adayı ana yürütme yoluna almadık

| Gerçek çalışma sırası | İlk token (s, süreç açılışı dahil) | Sıcak medyan (s/token) |
|---|---:|---:|
| Klasik A | 42,880 | 4,1144 |
| Aday A | 42,833 | 4,0563 |
| Aday B | 42,738 | 4,0723 |
| Klasik B | 43,248 | 4,1191 |

Sıcak medyan farkı iki çiftte **%1,41 ve %1,14**; ikisi de %5 eşiğinin
altında. Küçük, tek-girdili bir deneydir; üretim p95'i veya istatistiksel
olarak kesin bir hızlanma tahmini değildir. Dört cgroup koşusu da tavan
kontrolünden geçti. Beş çalışma (dört servis + ayrı GPU izi) aynı dört
ID'yi `[13,13,13,13]`, aynı 19×32.000 FP32 skor dosyasını ve aynı GPU
KV'yi verdi. Her sıcak adımda 6.328 grup/4.048.015.360 B blok okuma ve
5.294.946.304 B ağırlık H2D. Yeni dil kalitesi kıyası yapılmadı.

| İlk sıcak forward, aynı model/ayar ve ayrı CUPTI kayıtları | Klasik | Aday |
|---|---:|---:|
| Cihaz içi kopya | 36.224 | 896 |
| Durum sıfırlamaları dahil tüm memset işlemleri | 35.776 | 448 |
| Paket GEMV | 35.328 | 35.328 |
| Girdi + paket sonluluk denetimleri | 35.552 | 224 + 35.328 birleşik yazım |
| Dört baytlık durum D2H | 35.552 | 35.552 |

Kopya tasarrufu gerçektir: **35.328** cihaz kopyası ve **35.328**
sıfırlama kalktı; aynı sayıda paket hâlâ host'tan onay bekliyor.
Temel yolda bu işlemler zaten küçük. Her iki izde de ağırlık aktarımı
34.304 H2D çağrısıdır. Sonuç, gerçek disk ve bekleme gecikmesinin
azaldığını göstermez. Sonraki araştırma için aynı mikro-optimizasyonu
yinelemek yerine, eğitilmiş MoE uzmanlarının gerçekten gerekmediğinde
atlandığını ve bunun kaç bayt kazandırdığını ölçmek daha değerlidir.

**Yeniden üretim.** Ubuntu kanıt dizini
`E=/home/ilkergalipatak/harpq-gpu-finish.n7yTrF`. Deney dalı
`codex/finite-store-pilot`, kaynak `559edc0`; normal kitaplık
[önceki temiz ölçümün](EXTENT_CLOCKS.md) tanılamasız Release kopyasıdır.
GCC/G++12, CUDA 12.0/SM89, CUDA ve io_uring açık, scale tablosu açık.
Donanım: Ubuntu 24.04, Ryzen 7950X, RTX 4090 (580.178.04),
Samsung 980 PRO/ext4, PyTorch 2.7.1+cu126. Tek süreç/batch=1, ısınma yok.
Her süreçte soğuk özel model dosyaları, 4 GiB host cgroup, swap=0, 2.560
MiB CUDA istemci tavanı; GPU/RAM paket önbelleği 256/1.280 MiB. 16 sabit
girdi 8+8 prefill, dört greedy çıktı; GPU'daki KV SSD'ye yazılmaz.

Dört [bütçe servisini](CONSTRAINED_W6.md) `--compact-ram --sources extent`
ile ayrı ve yeni adlarla çalıştır: `packetStoreOffA, packetStoreOnA,
packetStoreOnB, packetStoreOffB`. Bir süreç kapanmadan diğerini başlatma.
Sıcak ileri geçişin CUDA faaliyetlerini ölçmek için, dört servis de bittikten
sonra adayla [bağımsız Nsight yakalamasını](EXTENT_CLOCKS.md) kullan.
Bu izde toplam bellek tavanları uygulanmaz; süreleri cgroup ölçümü değildir.

```sh
P=/home/ilkergalipatak/harpq-extent-phases.38wWSb
B=/home/ilkergalipatak/harpq-budget.Vff0L5
L=native/cuda/libharpq_torch_projection.so
C=/home/ilkergalipatak/harpq-compact.SwNGQu/clean-audit.json
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA/protocol/ids.npy
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
PYTHONPATH=src "$PY" scripts/audit_checked_store.py --root "$B" --ids "$Q" \
  --prior "$C" --profile "$P/clean-audit.json" --normal "$P/src/build/release/$L" \
  --candidate "$E/src/build/probe/$L" --device "$E/device-complete" --output "$E/replay-new.json"
```

Denetim kodu `52fd6a2`; rapor SHA-256:
`d6ae262c9dc60234fdb76bcd29ae509b86f9f2009b9a60f8c0435871ae3a4c93`.
Klasik ve aday CUDA kitaplıklarının hash'leri raporda; CUDA aday kaynağı
Ubuntu'da ayrıca `candidate.bundle` dosyasında tutulur. Geçmeyen eşiği
“kopya sayısı düştü” diye geçilmiş saymamak için normal yol korunmuştur.
Ubuntu'da adayla 31/31 native test, Mac ve Ubuntu'da 343 Python testi,
smoke ve iki golden geçti. CUDA testi; varsayılan/bağımsız stream,
satır sonları, pitch boşlukları, 1/2/8 token, NaN/Inf, işaretli sıfır ve
kirli durum sözcüğünü kapsar. Entegrasyon testi paketin seed olayını
beklediğini ve kendi durum sonucunu aldığını sayar; bütün prefix'ler ve
bozuk residual'da önceki sağlam aşamaya dönüş NumPy ile karşılaştırılır.
Mac'teki CUDA/Linux testleri platform gerekçesiyle atlandı.
