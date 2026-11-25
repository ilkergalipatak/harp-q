# Yeni W4 tabanı için W6/W8 residual'larının yeniden hazırlanması

Tek tarif; gizli test skorları bu tarife girmez. Orijinal Mistral BF16
ağırlıkları FP32'ye yükseltilir. Sabit iki aşamalı adayın **gerçekte
decode edilen W4** değeri çıkarılır. Bu artık hataya mevcut NumPy
kuantizerinin değiştirilmemiş group128, FP16 ölçekli iki aşaması uygulanır.
Yeni W6 ve W8, bu iki aşamayı sırayla W4'e ekler. İlk iki pack dosyasının
SHA-256'sı aynı kalmalı. Yeni tam paketin her aşamasının hizalı bayt
sayısı eski dört-aşamalı Mistral'daki aynı aşamaya eşit olmalı.

Paketleme deneyi dili puanlamaz. Tüm 224 projeksiyonda paket
doğrulaması ve CPU'da ilk/son gerçek tile için bağımsız artık-hata
kod/ölçek kontrolü gerekir. Sonraki **ayrı** kalite kapısı: önceden
sabitlenen 32×64 train penceresinde eski W6 ve W8'e karşı yeni W6 ve W8.
İki eşleşmenin her birinde ortalama NLL bozulmasının 10.000 pencere
bootstrap %95 üst sınırı ≤0,05 nat/hedef olmalı; ortalama yeni W6 kaybı
yeni W4'ten, yeni W8 kaybı yeni W6'dan yüksek olmamalı. Tüm native
prefix'ler yoğun referansla doğrulanmadan varsayılan değişmez. W4 için
ayrılmış test paneli üst katman ayarı için kullanılmaz.

## Gerçek paket ve canlı okuma sınırı

Ubuntu'da 224 matris yeniden paketlendi. Her matristeki iki alt pack'in
SHA-256'sı sabit W4 ile birebir eşleşti. Yeni W6/W8 kod ve ölçekleri,
her matrisin ilk ve son 128×128 tile'ında NumPy ile tekrar üretildi:
448 gerçek tile, 896 aşama karşılaştırması. Birleştirici 47.104
paketin yerini değiştirdikten sonra her payload'ı tekrar doğruladı.
Dört aşamada ayrı ayrı 1.897.922.560 B hizalı pack; toplam
7.591.690.240 B. Bu, paylaşılan FP32 parametreler, index/manifest,
KV ve çalışma alanını **içermez**. Özgün model veya W4 adayı değişmedi.

Birleştirilmiş dört-aşamalı aile `6d579de4e98700c512eba2a7fd5fa1a0b95eeb5722d12a44f9c9b38cdcd7bf2f`,
matris makbuzu `1c8f6e880362af0c16e997482037d24f5322b5c60799f413a554e7a1453599c6`.
Yürütücü yalnız yeni projeksiyon paketini native oturumda açar; doğrulanan
özgün model dizininden tokenizer, config, matris şekilleri ve ortak
parametreleri alır. Üretimde dense projeksiyon veya orijinal shard açmaz.

Ubuntu 24.04.4, RTX 4090, sürücü 580.178.04, ext4, Torch 2.7.1+cu126,
TF32 kapalı. “The sky is”, batch=1, 4 giriş ID'si, en çok 4 greedy
çıktı. GPU/RAM base cache 256/1.280 MiB, kompakt RAM, sınırlı READV,
aktif KV GPU'da. Her ileri geçişe **4 GiB ağırlık-okuma tavanı**
(toplam RAM/VRAM tavanı değildir); uygun hassasiyetler yalnız W4/W6.
Soğuk W4 3.795.845.120 B; üç sıcak W6 adımının her biri 4.048.015.360 B
doğrudan ağırlık okudu. H2D 3.708.235.776 B → 5.294.946.304 B/adım.
İlk decode'da tüm süreç `read_bytes` sayacı paketlerden 126.976 B
fazlaydı; sürecin bütün okumalarıyla paket trafiğini karıştırma.
En son aktif KV 1.835.008 B. Çıktı ID'leri `[272,3607,354,272]`,
devam metni “the limit for the”. Dört token bir dil kalitesi testi değildir.
İşler aynı makinedeki kalite koşularıyla örtüştü; warm-up/zamanlama yok,
gecikme veya throughput kıyaslaması yapılmaz.

Bağımsız yoğun tekrar yalnız aday paketten açılan ağırlıklar ve GPU'da
FP32 hesap kullandı. Önbelleksiz tam nedensel ileri geçişte, ilk dört
pozisyon W4, kalan üçü W6 idi. 7×32.000 skorda en büyük mutlak fark
0,00001717; yedi argmax ve üretilen dört ID aynı. Bu referans kuantize
paketin matematiğinindir, özgün BF16 modelin çıktısı değildir.

## Kalibrasyon kapısı: geçti; her iki üst hassasiyette küçük kayıp var

32 sabit WikiText-2 **train** penceresi, toplam 2.048 hedef; eski ve yeni
paketler için aynı giriş, etiket, model ve hesap. Bunlar W4'ün ayrı
8.192 hedefli test sonuçlarıyla aynı payda değildir. Denetim bütün kelime
skorlarından FP64 kayıpları ve eşleşik pencere bootstrap'ını yeniden hesapladı.

| Prefix | Eski PPL | Yeni PPL | Yeni − eski ortalama NLL (nat/hedef), %95 aralık |
|---|---:|---:|---|
| W2 | — | 38.935,81 | Bu çalışmada eski kol yeniden puanlanmadı; base pack aynı |
| W4 | 183,95¹ | 23,42 | [Önceki kalibrasyon¹](W4_GROUP_BALANCE.md); yeni paketin 2.048 logit satırı önceki adayla bit düzeyinde aynı |
| W6 | 19,8661 | 19,9517 | +0,00430 [−0,00895; +0,01796] |
| W8 | 17,8929 | 18,1553 | +0,01455 [+0,00443; +0,02384] |

Üst sınırlar +0,05 nat/hedefin altında, yeni ailenin ortalama kaybı W4 → W6
→ W8 azalıyor. **Eskiye göre W8 kaybı artmış durumda**; küçük ve tolerans
içinde olması eşdeğerlik veya üstünlük ispatı değildir. W2 tek başına
sonlu ve yürütülebilir, ancak bu veride dil kalitesi için kullanışlı değil.
Yeni aile deneysel; varsayılan kodlama değişmedi.

Her W2/W4/W6/W8 için gerçek oturumda sıfır ağırlık cache'i ile 4+1 konum
çalıştı. Dört prefix'in tamamında argmax'lar eşit, toplam 20×32.000 skorda
en büyük mutlak fark 0,00005079. İki ileri geçişte de tüm 224 projeksiyon,
beklenen doğrudan okuma ve H2D baytları görüldü; ilk dört KV satırı korundu.
W4 test ve üst-prefix denetimleri temiz Ubuntu kopyasında ham logitlerden
bayt düzeyinde aynı JSON'ları üretti. Üst-prefix denetimi SHA-256:
`71749b7594353e1933692ea7c3bd05e8d6dd129e51c3113909743410e926d2a2`.
Mac ve Ubuntu'da 359'ar Python testi, smoke ve iki golden kontrolü geçti.

Sıradaki karar için bu 32 pencereden bağımsız W6/W8 verisi ve aynı gerçek
RAM/VRAM tavanlarında yeni aile ile konvansiyonel motorun kalite, ilk token
ve decode ölçümleri gerekiyor. Bu çalışmadaki eşzamanlı işler o süreleri
ölçmek için kullanılmamalı.

## Aynı makinede tekrar

**Mevcut TinyLlama-1.1B için gerileme kontrolü.** Mistral için yeniden
kodlanan ağırlıklar burada kullanılmadı. Aynı temiz kaynakta (`6c5ba96`),
aynı 4090'da, mevcut TinyLlama paketiyle iki 4-ID prompt ayrı ayrı ve
birlikte çalıştırıldı. W4 prefill → üç W6 decode; her geçişte tam
537.788.416 B ağırlık okuması, GPU ağırlık cache'i 0 MiB, kompakt RAM
cache 256 MiB. Sınır bir bayt azaltıldığında tek token yayımlanmadı.

| Prompt | Paketli native ve bağımsız yoğun kuantize referans | Özgün ağırlıklarla FP32 greedy |
|---|---|---|
| The sky is | `[278,4046,29889,13]` → “the limit.\n” | Aynı dört ID |
| The sun is | `[20493,297,278,9755]` → “rising in the east” | `[528,2827,29892,278]` → “shining, the” |

İki yoğun referans farklı soruları yanıtlar: paketin doğru yürütülmesi
iki promptta da doğrulandı; özgün modelle aynı serbest üretim yalnız ilk
promptta görüldü. Bu sekiz token dil kalitesi ölçümü değildir.
Komutlar [TinyLlama kontrol tarifinde](ALIGNED_READ_LIMIT.md); bu koşuda
`check_read_cli.py` ayrıca `--extents` ile çalıştı. Kanıt kökü Mistral
ile aynı: `tiny-regression/report.json`, `tiny-quantized.json` ve
`tiny-original.json`. Son iki raporun SHA-256'sı sırasıyla
`387973cf34d48ade80226a028cada51788bb43cc010f3bd5da06e0e1f98fc0dd`
ve `06b863df21729494355e44c38a8f8fcadf6534d10e810e59b31e15fc4ea7dcdf`.

### Mistral ailesi

Aşağıda `P`, `CAL`, `A` ve `E` [ayrık W4 çalışmasındaki](W4_DISJOINT_CONFIRMATION.md)
yollardır. Yeni ağırlıklar indirilmez. Ailenin paketleri ve büyük ham
çıktıları Git dışındadır. Kalibrasyon skorlaması bağımsız çalıştırılabilir;
doğrulama komutu ayrıca aynı kökteki gerçek üretim kayıtlarını bekler.

```bash
cd "$E/verified"
OUT=$(mktemp -d /home/ilkergalipatak/harpq-suffix-repeat.XXXXXX)
PY="$A/venv/bin/python"
I=/home/ilkergalipatak/harpq-kvshift.5AnKxY/inputs/cal.npy
LIB=/home/ilkergalipatak/harpq-native-extent.psIVkZ/src/build/e/native/cuda/libharpq_torch_projection.so
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
set -e
"$PY" scripts/repair_mistral_suffix.py --pilot "$P" --cal "$CAL" --library "$LIB" --out "$OUT/repaired"
R=1c8f6e880362af0c16e997482037d24f5322b5c60799f413a554e7a1453599c6
"$PY" scripts/merge_repaired_mistral.py --pilot "$P" --parts "$OUT/repaired" --parts-sha "$R" \
  --library "$LIB" --out "$OUT/family"
F=6d579de4e98700c512eba2a7fd5fa1a0b95eeb5722d12a44f9c9b38cdcd7bf2f
args=(--pilot "$P" --library "$LIB" --family "$OUT/family")
"$PY" scripts/stream_repaired_mistral.py stream "${args[@]}" --family-sha "$F" --out "$OUT/adaptive"
"$PY" scripts/stream_repaired_mistral.py replay "${args[@]}" --family-sha "$F" \
  --stream "$OUT/adaptive" --out "$OUT/adaptive-dense"
for arm in old repaired native; do
  "$PY" scripts/score_repaired_suffix.py "$arm" "${args[@]}" --ids "$I" --out "$OUT/prefix-$arm"
done
"$PY" scripts/audit_repaired_suffix.py --root "$OUT" --family "$OUT/family" --cal "$CAL" \
  --ids "$I" --library "$LIB" --out "$OUT/suffix-audit.json"
```
