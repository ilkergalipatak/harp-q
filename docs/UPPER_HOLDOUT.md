# Mistral-7B: üst hassasiyetlerin ayrık doğrulaması

## Skorlar açılmadan sabitlenen sözleşme

Tek aile: [değişmemiş dört-aşamalı paket](W4_SUFFIX_REPAIR.md),
SHA-256 `6d579de4e98700c512eba2a7fd5fa1a0b95eeb5722d12a44f9c9b38cdcd7bf2f`.
Yeni eğitim, paketleme veya ölçek seçimi yok. Soru: W4 iyileştirmesinden
sonra W6 ve W8'de gözlenen küçük kalite maliyeti, bağımsız girdilerde
0,05 nat/hedef sınırının altında kalıyor mu?

1. Aynı ham WikiText-2 test token akışını 64 eşit dilime ayır. Her dilimde
   [W4 protokolünün](W4_DISJOINT_CONFIRMATION.md) deterministik merkeze
   yakın seçim kuralıyla 65 ID al. W4 çalışmasının 128 test aralığı ile
   dışladığı 128 eski aralığın **tamamından** en az 64 kullanılmamış
   ID uzaklık bırak. Yeni pencereler en az 64 ID aralıklı ve benzersiz
   olmalı; hiçbir tam 65-ID dizisi ham train akışında bulunmamalı. Bir
   kontrol geçmezse başka pencere denenmez. Bu, ön eğitim verisiyle
   çakışma testi değildir. Başlangıçları ve dosya hash'lerini ilk skor
   alınmadan kilitle.
2. Aynı 64×64=4.096 hedefte eski W6/W8 ve yeni W4/W6/W8. Karşılaştırma
   için ayrıca özgün ağırlıklar (FP32 hesap) ile sabit llama.cpp Q4_K_M
   ve Q6_K. Pencereler bağımsız, KV paylaşılmaz. Tüm FP32 logitleri
   sakla ve FP64 log-sum-exp ile her hedefin kaybını tekrar hesapla.
   Konvansiyonel temsiller aynı fiziksel bayt sayısına zorlanmaz.
3. Her üst prefix için birincil fark: aynı pencerede yeni eksi eski NLL.
   Metin sırasında komşu ikişer pencereyi blok say (32 blok).
   Aynı PCG64(20261125) ile 10.000 blok bootstrap örneği, iki taraflı
   yüzde 2,5/97,5 kantilleri. **İki** üst sınır da ≤+0,05 ve ortalama
   yeni W4 ≥ W6 ≥ W8 olmalı. W6/W8 farkı pozitifse maliyet olarak
   raporla; tolerans üstünlük değildir. Başarısızlıkta aynı veride ayar
   arama veya varsayılan değiştirme.
4. İlk pencerenin dört prompt ve bir teacher-forced decode konumunda
   yeni W4/W6/W8 için ayrı gerçek native paket geçişleri. Sıfır ağırlık
   cache'i; GPU KV'nin önceki dört satırı korunmalı, 224 projeksiyon
   ve her prefix'in beklenen fiziksel/H2D baytları görülmeli. Yoğun
   paket matematiğine göre her 32.000 skorda atol=rtol=0,002 ve aynı
   argmax. Bu çalışma zamanlama deneyi değildir.

## RTX 4090 sonucu

Eski ve yeni paketleri aynı 4.096 etikette karşılaştırdık. 64 pencerenin
adresleri önceki 256 aralığı ve 64-ID tamponunu dışlar. Ham parquet dosyaları
ikinci kez tokenleştirildiğinde aynı giriş protokolü yeniden üretildi:
`44b5026c48d21e39c29430b465390f6ee0b458ca4b7c81334e6715f1aec3f35d`.

| Temsil | Ortalama NLL | PPL (düşük iyi) |
|---|---:|---:|
| Yeni HARP-Q W4 | 3,22497 | 25,153 |
| Eski → yeni HARP-Q W6 | 3,03131 → 3,04096 | 20,724 → 20,925 |
| Eski → yeni HARP-Q W8 | 2,92902 → 2,94503 | 18,709 → 19,011 |
| llama.cpp Q4_K_M | 2,88584 | 17,919 |
| llama.cpp Q6_K | 2,87179 | 17,669 |
| Özgün BF16 değerleri, FP32 hesap | 2,86679 | 17,580 |

Yeni − eski ortalama fark W6 için **+0,00966 nat/hedef** (%95 blok
aralığı +0,00069 ile +0,01858); W8 için **+0,01601** (+0,01072 ile
+0,02168). İki aralık da sıfırın üzerinde: maliyet var. İki üst sınır
da +0,05'in altında ve yeni ailenin W4→W6→W8 kayıpları azalıyor:
önceden konulan deney eşiği geçti. Konvansiyonel kontrol daha iyi;
varsayılan değiştirilmedi. Sonuç yalnız bu örneklem ve model için.

Kalite hesabında eski/yeni bütün 224 projeksiyon yoğun kuantize matematikle
çalıştı. Gerçek SSD yolundaki ayrı kontrol: her W4/W6/W8 için önce dört,
sonra mevcut GPU KV ile bir konum; altı ileri geçişte 15×32.000 logitin
tamamı yoğun karşılıkla uyuştu, 15 argmax aynı; en büyük mutlak fark
0,00003911. Sıfır ağırlık cache'i; W4/W6/W8 geçişi başına sırayla
3.795.845.120 / 5.693.767.680 / 7.591.690.240 B hizalı okuma.
Ubuntu 24.04.4, RTX 4090, sürücü 580.178.04, ext4/NVMe, Torch
2.7.1+cu126; kalite için ısınma/zamanlama yok. Asıl kanıt kökü:
`/home/ilkergalipatak/harpq-upper-test.IIZMMv`, denetim SHA-256
`67c5c169e8cb2a0683c232b52e6d16e63e9878214271eb2d6a74156f6b931ffa`.

## Çevrimdışı tekrar

```bash
U=/home/ilkergalipatak/harpq-upper-test.IIZMMv
C=/home/ilkergalipatak/harpq-w4-confirm.xLPxfe
P=/home/ilkergalipatak/harpq-mistral.1EkKjY
A=/home/ilkergalipatak/harpq-model-pilot.XXprIs
B=/home/ilkergalipatak/harpq-budget.Vff0L5
L=/home/ilkergalipatak/harpq-native-extent.psIVkZ/src/build/e/native/cuda/libharpq_torch_projection.so
X=/home/ilkergalipatak/harpq-frontier.JjUrQ1/score-control
PY="$A/venv/bin/python"
cd "$U/verified"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# Ham çıktılardan tekrar (yeni sonuç dosya adı gerekir):
"$PY" scripts/audit_upper_holdout.py --root "$U" --prior "$C" --library "$L" --out "$U/replayed-new.json"
# Yeniden ölçüm için yeni dizin; mevcut deneyin üstüne yazma:
OUT=$(mktemp -d /home/ilkergalipatak/harpq-upper-repeat.XXXXXX)
TRAIN=/home/ilkergalipatak/harpq-calibration.kDmHUl/collection/data/wikitext-2-raw-v1/train-00000-of-00001.parquet
"$PY" scripts/freeze_upper_holdout.py --pilot "$P" --prior "$C" --train "$TRAIN" \
  --test "$A/assets/data/wikitext-2-raw-v1/test-00000-of-00001.parquet" --out "$OUT/inputs"
args=(--pilot "$P" --inputs "$OUT/inputs" --family "$C/family" --library "$L")
for arm in old repaired native; do "$PY" scripts/score_upper_holdout.py "$arm" "${args[@]}" --out "$OUT/$arm"; done
for j in 0 1; do
  "$PY" scripts/score_upper_holdout.py original "${args[@]}" --half "$j" --out "$OUT/original$j"
  "$PY" scripts/score_upper_holdout.py q4_k_m "${args[@]}" --half "$j" --exe "$X" --gguf "$B/fixtures/q4.gguf" --out "$OUT/q4_k_m$j"
  "$PY" scripts/score_upper_holdout.py q6_k "${args[@]}" --half "$j" --exe "$X" --gguf "$B/mistral-q6_k.gguf" --out "$OUT/q6_k$j"
done
"$PY" scripts/audit_upper_holdout.py --root "$OUT" --prior "$C" --library "$L" --out "$OUT/audit.json"
```
