# Mistral-7B: aynı soğuk paket bütçesinde hassasiyeti nereye vermeli?

## Kalibrasyon öncesi sabitlenen karar

[İki seçilmiş vakadaki tanıyı](MISTRAL_TAIL.md) genel çözüm saymamak
için ayrı bir veri bölümü kullan. Bu **tarama** WikiText-2 train'deki
mevcut 32 pencere × 64 gerçek sonraki-token hedefiyle sınırlıdır.
Bu pencereler geçmiş kuantizer çalışmalarında kullanılmıştır; yeni test
veya bağımsız yayın kanıtı değildir. Çıkarım sırasında token yasaklama,
yeni ağırlık uydurma ve model indirme yok.

Sabitlenmiş mevcut dört aşamalı pakette ilk sekiz konum her projeksiyonda
W4. Sonraki 56 konumda attention her zaman W6; 32 katmanda MLP seçenekleri:

| Kol | gate | up | down | Rol |
|---|---:|---:|---:|---|
| standard | W6 | W6 | W6 | Eşlenik kontrol |
| down | W4 | W6 | W8 | Önceden seçilen **tek birincil aday** |
| up | W4 | W8 | W6 | Tanısal karşılaştırma; birincil aday düşerse yerine seçilmez |

W4→W6/W8 her seferinde gerekli alt aşamaları içerir. Her katmanda
gate'in bırakılan 3. aşaması ve hedefin eklenen 4. aşaması için paket
sayısı, mantıksal uzunluk toplamı ve paket başı 4096 hizalı toplamı
doğrudan mevcut indeksten karşılaştır: hiçbirinin artmasına izin verme.
Bu **soğuk paket geometrisidir**, akışın SSD/cache davranışını ölçmez.
İki tanı örneğinin skorları bu tarama puanına katılmaz.

Her kolda aynı 224 projeksiyon ve tam 32.000 skorlu Ubuntu/RTX 4090 FP32
yoğun referans. Tüm 32×8 ortak konum arşivlenmiş W4 kolunu
`atol=rtol=.002` içinde ve her argmax'ta yeniden üretmeli. Birincil
ölçümler: gerçek etiketin FP64 log-sum-exp NLL'si; kuantize seçimin özgün
modeldeki sırasının ≥1.000 olduğu konumlar; bu sayının 21984 dışındaki
bileşeni. Orijinal model skorları ayrı, hash'le sabitlenmiş çalışmadan.
Birincil aday ilerlemek için dört koşulu **birlikte** sağlamalı:

- Ortalama aday−standart NLL ≤0.
- Eşlenik, 32 pencere üzerinden bootstrap %95 aralığının üst sınırı <+0,02
  nat/hedef (10.000 örnekleme, seed 20261126).
- Toplam ağır sapma sayısı kesin azalmalı.
- 21984 dışındaki ağır sapma sayısı artmamalı.

Başarısızlıkta aynı train üzerinde değişik matris dağılımları aramaya
devam etme. Geçerse yeni, önceki seçimlerin dışında dondurulmuş bir
panel ve gerçek SSD→RAM→GPU doğrulaması gerekir. Hiçbir durumda buradan
hız, VRAM veya üretim varsayılanı kararı çıkmaz.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OPENBLAS_NUM_THREADS=1 "$PY" scripts/mistral_mlp_budget.py \
  "$TRAIN_IDS" "$W4_TRAIN_STUDY" "$PACKET_STUDY" "$NEW_OUTPUT"
```

Asıl Ubuntu'da `PACKET_STUDY=/home/ilkergalipatak/harpq-packet-kernel.Tj09tB/study`.
Önce `PYTHONPATH=src:scripts "$PY" -c 'import sys; from pathlib import Path; from packet_clock import check_builds; check_builds(Path(sys.argv[1]))' "$PACKET_STUDY"`.
İlk başlatmada üst klasör verilince SHA kontrolünde, skor üretilmeden durdu;
başarısız çağrı günlüğü korundu. İkinci çağrıda yalnız bu dizin düzeltildi.
