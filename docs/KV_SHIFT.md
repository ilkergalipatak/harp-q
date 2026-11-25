# Aynı baytla K/V residual'ını erkene alma: Mistral-7B

**Karar:** Aynı ağırlık trafiğinde ortalama tahmin kaybı hem kalibrasyonda
hem ayrı testte düştü. Ancak testte 32 pencerenin 23'ünde iyileşme vardı;
önceden konan eşik 24'tü. Adayı üretim politikasına veya varsayılan
üreticiye eklemiyoruz.

## Ölçümden önceki karar

[Önceki deneyde](READ_BUDGET_QUALITY.md) daha fazla residual okumak kalite
kazandırdı, ama daha fazla disk ve süre gerektirdi. Burada **yalnız zamanlama**
değişir: uzunluğu önceden bilinen 64-token prompt sekiz eşit gruptur.
Referans tüm projeksiyonları ilk grupta W4, kalan yedisinde W6 kullanır.
Aday yalnız 32 katmanın K ve V projeksiyonlarının üçüncü aşamasını son
gruptan ilkine taşır. Canlı KV tensörleri taşınmaz, GPU'da kalır.

- Mevcut WikiText-2 train ve test dosyalarının her birinden 32 ayrı
  65-ID pencere. Başlangıç: `(16*i+11)*N//512-32`, i=0..31. Önceki
  mixed, interactions, signal deneylerinin aynı split'teki tüm 129-ID
  aralıklarıyla kesişim olmamalı. Girdiler herhangi bir kayıp görülmeden
  dondurulur; 32×64 sonraki-token hedefi, teacher forcing, eğitim yok.
- Kalibrasyon: kayıp farkı erken eksi referans; önceki çalışmadaki gibi
  ortalama ≤−0,05 nat/hedef, en az 24/32 sıkı kazanım, pencere bootstrap
  (10.000, seed 20261125) %95 üst sınır <0. Üçü birden geçerse, aynı
  kuralla ayrı test dosyasında doğrulama. Aksi halde **test puanlanmaz**.
  Eşik tutmazsa varsayılan politika değişmez; ikinci aday aranmaz.
- Mekanizma kontrolü sonuç ne olursa olsun: ilk eğitim penceresinin
  64 konumu iki kolda da gerçek native paket yolunda yürütülür. Her
  grupta yüklenebilen tam prefix mevcut olmalı. CRC fallback kabul edilmez.
  Her matris için sekiz geçişte toplam SSD/H2D ve aşama kullanımı iki
  kolda eşit olmalı. Her adımda gerçek Linux blok baytı = native tahsilat
  = bağımsız manifest hesabı, ≤4 GiB. Ayrı yoğun nedensel referansla tüm
  logitler atol=rtol=0,002 ve argmax aynı olmalı. Bu tek çift hız yarışı
  değildir. Tüm kalibrasyon pencerelerinin native yürütüldüğü iddia edilmez.

İkincil, betimleyici karşılaştırma: kalibrasyon geçtikten sonra, doğrulama
sonucu görülmeden, aynı doğrulama girdilerine özgün BF16→FP32, llama.cpp
Q4_K_M ve Q6_K kalite kontrolleri eklendi. Bunlar aynı disk kotası altında
süre veya trafik kontrolleri değildir ve ana karar eşiğine girmez.

## Gerçek disk ve GPU aktarımı

Ubuntu 24.04.4, RTX 4090 (580.178.04), SM89 Release, PyTorch 2.7.1+cu126,
CUDA araç seti 12.0.140, ext4/Samsung 980 PRO. Tam Mistral-7B-v0.1, yeni
süreç, soğuk model dosyaları, batch=1; sekiz adet 8-konumluk prefill, haricî
ısınma yok. 4 GiB host cgroup, swap kapalı, 2.560 MiB CUDA MPS istemci;
256/1.280 MiB seçici GPU/kompakt RAM base cache. Aynı C++/CUDA kütüphane,
stage kaynağı ve tam FP16 ölçek tablosu. Aşağıdaki sayılar model açılış
taraması değil, sekiz ileri geçişteki gerçek projeksiyon ağırlığı okumalarıdır.

| Yerleşim | 1. grup SSD (B) | 2–7. grup, her biri (B) | 8. grup SSD (B) | Toplam SSD (B) | Toplam H2D (B) |
|---|---:|---:|---:|---:|---:|
| Referans | 3.795.845.120 | 4.048.015.360 | 4.048.015.360 | 32.131.952.640 | 40.772.859.904 |
| K/V erken | 3.869.245.440 | 4.048.015.360 | 3.974.615.040 | 32.131.952.640 | 40.772.859.904 |

İki kolda ortak toplam mantıksal SSD verisi 31.380.890.100 B; hizalı okuma
oranı 1,02393. GPU'ya daha çok veri taşınabilmesinin nedeni, RAM cache
isabetlerinin de H2D gerektirmesidir. W6 kullanılan matris sayısı referansta
`[0,224,224,224,224,224,224,224]`, erken yolda
`[64,224,224,224,224,224,224,160]`. KV cache son grupta 16 MiB, GPU'da.
Yoğun referansa göre iki kolda da 64/64 argmax aynı; en büyük mutlak logit
farkı sırasıyla 0,00004769 ve 0,00006581. Sekiz grubun toplam süreleri
42,12 ve 42,19 saniye (açılış hariç, tek koşu/kip, sayaçlar açık).
Bu iki süre performans üstünlüğü veya istatistiksel eşdeğerlik kanıtı değil.

## Kalite ve kapı kararı

| 32 pencere × 64 hedef | Referans PPL | Erken K/V PPL | Ortalama Δ NLL ve %95 aralık | Kazanılan pencere | Karar |
|---|---:|---:|---|---:|---|
| Kalibrasyon (train) | 40,30 | 21,36 | −0,635 [−0,951; −0,373] | 28/32 | Geçti |
| Doğrulama (ayrı test) | 33,45 | 24,15 | −0,326 [−0,512; −0,166] | 23/32 | **Geçmedi** |

Kayıp farkı erken eksi referans; negatif daha iyi. Pencere bazında medyan
fark sırasıyla −0,274 ve −0,151 nat/hedef. Ayrı testte ilk sekiz konumda
ortalama fark −1,566; sonraki 56 konumda −0,148. Etki boyutu ve bootstrap
koşulları geçti; eksik kalan koşul, faydanın pencerelere yaygınlığı.
Bir pencere için eşiği gevşetmedik. Bu, eşit baytta hiç etki olmadığı
anlamına gelmez; geniş kullanım için önceden istenen kanıt yetersizdir.

Aynı doğrulama örneklerinde özgün BF16 değerleri/FP32 hesap **19,21**,
llama.cpp Q6_K **19,36**, Q4_K_M **19,66** PPL verdi (düşük daha iyi).
Erken politika kendi referansına karşı farkı daralttı, bu kalite kontrollerini
geçmedi. Serbest üretim, tam WikiText, başka model/hardware veya gecikme
avantajı iddiası yok. Bu doğrulama pencerelerinden ayar seçilmemeli.

## Yeniden üretim

Sabit modeli ve kaynakları [önceki deneydeki](READ_BUDGET_QUALITY.md)
`PILOT, LIB, PY, R` ile kullanın. `OUT` yeni bir özel dizin, `MIXED`,
`INTER`, `SIG` önceki üç deneyin kökleri, `TRAIN/TEST` sabit WikiText
parquet dosyalarıdır. `R/fixtures/full` yalnız bu deneye ayrılmış kopya
olmalıdır; native koşu bu dosyaların sayfa önbelleğini soğutur.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$PY" scripts/freeze_kv_shift.py --pilot "$PILOT" --train "$TRAIN" --test "$TEST" \
  --mixed "$MIXED" --interactions "$INTER" --signal "$SIG" --out "$OUT/inputs"
score() {
  "$PY" scripts/score_kv_shift.py --root "$OUT" --pilot "$PILOT" --library "$LIB" --phase "$1"
}
score cal
# Bu deneyde kalibrasyon geçti. Geçmeyen durumda aşağıdaki iki komut çalıştırılmaz.
score confirm
# EXE: READ_BUDGET_QUALITY.md'de kullanılan ve hash'i denetlenen score-control.
"$PY" scripts/kv_shift_controls.py --root "$OUT" --budget "$R" --pilot "$PILOT" \
  --library "$LIB" --exe "$EXE"
native() {
  systemd-run --user --quiet --wait --pipe --working-directory="$PWD" \
    -p MemoryMax=4G -p MemorySwapMax=0 -p RuntimeMaxSec=300s /usr/bin/env PYTHONPATH=src \
    "$PY" scripts/budget_scope.py --host-gib 4 --arm harp --cache-ram-mib 1280 \
    --compact-ram --sources stage --kv-shift "$1" --name "$2" --root "$R" \
    --library "$LIB" --ids "$OUT/inputs/cal.npy"
}
native uniform shiftUniform && native shift shiftEarly
"$PY" scripts/audit_kv_shift.py --root "$OUT" --budget "$R" --library "$LIB" --output "$OUT/audit.json"
"$PY" scripts/check_kv_shift_witness.py --root "$OUT" --budget "$R" --library "$LIB"
```

Denetleyici ham 32.000 logitten kaybı FP64 ile yeniden hesaplar.
Kalibrasyon geçerse doğrulama sonuçları olmadan, geçmezse doğrulama
skor klasörü varken rapor yazmayı reddeder. İki ayrı 32 satırlık küme
referansta aynı batch'te, bağımsız nedensel attention geçmişleriyle çalışır;
yoğun matris arabelleği yalnız hesap referansıdır. Native modelde
her geçişte 224 gerçek çağrının adı,
prefix'i, SSD/H2D baytları ve GPU/RAM isabetleri kaydedilir.

Kaynak `7c52136`; Ubuntu `/home/ilkergalipatak/harpq-kvshift.5AnKxY`.
Soğuk native koşular `/home/ilkergalipatak/harpq-budget.Vff0L5/{shiftUniform,shiftEarly}`.
Temiz checkout iki ID dizisini ve protokolü bayt bayt yeniden üretti;
aynı ham delillerden çıkan `clean-audit.json` SHA-256:
`c57f5cdfc68efbcb84079d314dcfb9b21630de785b494e3f1df30399c8ed5339`.
Toplam baytı koruyup 4.096 B'yi başka projeksiyona yazan bellek-içi negatif
kontrol reddedildi. Önceki kalite deneyinin özgün model ve Q4_K_M
girdileri yeni araçla tekrar çalıştırıldığında tüm logit dosyaları birebir
aynı kaldı. Mac ve Ubuntu'da 333 Python testi, smoke ve iki golden geçti;
native kütüphane değişmedi. Model, ham logit ve büyük çıktılar Git dışıdır.
