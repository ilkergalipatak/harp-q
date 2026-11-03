# HARP-Q — Düşük-bit kalibrasyon pilotu C1

Tarih: 2026-11-03. Deney sözleşmesi: `SPEC_CALIBRATION_PILOT.md`.
Durum: aday paketleri hazırlanıyor; aşağıdaki tanı tamamlandı, dil modeli kalite kararı bekliyor.

## Sorun ve tanı

P0'da nominal 4-bit kalite kaybı görüldü (`REAL_MODEL_PILOT.md`). Eski 154 matrisin yeniden
kuantizasyonu ile P0 v2 paketlerinden çözülen prefix2 ağırlıkları birebir eşleşti. Bu kontrolde
paketleme/okuma hatası bulunmadı. Bu, bütün olası sayısal hataları dışlayan bir ispat değildir.

2048 **train** token'ından FP16 teacher giriş enerjisi, her matriste 256 tanısal giriş satırı
toplandı. Aşağıdaki medyanlar matrisler üzerinde eşit ağırlıklıdır; parametre sayısı ağırlıklı
model kaybı değildir. Yerel çıktı hatası `E[||(Q-W)x||²] / E[||Wx||²]` ile ölçüldü.

| Eski prefix2 tanısı | Attention (88 matris) | MLP (66 matris) |
|---|---:|---:|
| Yerel çıktı hatası / RTN4 hatası, medyan | 3,715× | 2,884× |
| Pozitif / negatif ağırlık MSE'si, medyan | 1,807× | 1,910× |
| Negatif ortalama `(Q-W)` bias'ı olan matris | 88/88 | 66/66 |
| Giriş kanalı enerji maksimumu / ortalaması, medyan | 88,68× | 36,16× |

Eski fitter her 2-bit residual aşamasını ayrı, ağırlık hatasına göre uyduruyor. Birlikte kullanılan
ilk iki aşamanın çıktı hatasını doğrudan optimize etmiyor ve giriş kanallarını eşit önemde sayıyor.
Ayrıca int2 kodları `{-2,-1,0,1}` ve ölçekler negatif olamadığı için iki aşamanın toplam aralığı
`[-2(s1+s2), +(s1+s2)]`; pozitif/negatif temsil aralıkları simetrik değil. Gözlenen işaret bias'ı
bu sınıra uyuyor, ancak tek başına bütün PPL kaybının nedeni olduğunu kanıtlamıyor.

## Değişiklik ve kontrol grupları

Varsayılan kuantizer ve native kernel değiştirilmedi. Yeni opt-in NumPy fitter:
`harpq.calibration.quantize_calibrated(weights, input_second_moment=...)`.

- İlk iki int2 kod dizisi ve FP16 ölçekleri birlikte uydurulur. Sabit hedef
  `0.05 × hata(prefix1) + hata(prefix2)`; iki başlangıç, sekiz güncelleme.
- Her grup, saklanacak FP16 ölçeklerle hedef düşüp prefix2 hatası kötüleşmiyorsa değiştirilir.
  Bu garanti yerel eğitim hedefi içindir; held-out PPL, prefix1 veya prefix4 garantisi değildir.
- `None`: aktivasyonsuz joint-fit ablation. İkinci aday: giriş ikinci momentleri ve %1 enerji
  tabanı ile diagonal ağırlıklı joint-fit. Tam Hessian, GPTQ veya AWQ uygulaması değildir.
- Stage3/4 yeni residual üzerinde eski yöntemle uydurulur. Tile/group128, bağımlılıklar ve v2
  formatı aynı; ek inference tensoru, offset veya aktivasyon sidecar'ı yok.

FP16, eski p2, RTN4, joint p2 ve diagonal p1/p2/p3/p4 birlikte raporlanacak. Attention-only ve
MLP-only eski p2 kontrolleri validation'da ölçülür; etkileri birbirine toplanmaz.

## Veri, kapsam ve kabul eşiği

Model/data revision'ları ve kilitli Linux ortamı P0 ile aynı. Kalibrasyon yalnız WikiText train'in
ilk dört ayrık 512-token penceresi: 2048 token. Evaluation: validation pencereleri0–7 ve P0'da
görülmemiş test pencereleri8–15; her split'te 8×512=4096 sonraki-token hedefi. P0 test0–7 PPL'si
bu yeni test kesitiyle eşleştirilmiş karşılaştırma olarak kullanılamaz. Tam WikiText-2 sonucu değil.

Önceden dondurulmuş eşik: diagonal p2 PPL'si **iki split'te de** eski p2'den en az %5 düşük,
diagonal p4 en fazla FP16'nın1,05 katı ve bütün prefix'ler finite. Payload/physical pack baytları
değişmeyecek. RTN ve unweighted ablation saklanacak; başarısızlığı gizlemek için aday/split seçimi
veya eşik değişikliği yapılmayacak. Bu küçük pilot istatistiksel üstünlük veya Q1 yeterlilik kanıtı değil.

Tam-model çalıştırma yine **dense FP16 rekonstrüksiyon**. Kuantize disk boyutları gerçek olsa da
VRAM kazancı, SSD bytes/token veya kernel hızlanması bu model koşusundan çıkarılamaz. Native
kalibre-paket testi yalnız mevcut kernelin sayısal uyumluluğunu ayrıca kontrol eder.

## Kaynak ve yeniden üretim

Linux deney kökü: `/home/ilkergalipatak/harpq-calibration.kDmHUl`.
P0 assets/venv/paketleri `/home/ilkergalipatak/harpq-model-pilot.XXprIs` altında salt okunur kullanılır.

- Toplama: `3a99a7f`, `collection/`; bütün train girdi/ikinci-moment ve token SHA-256'ları.
- Fitter ve paket hazırlama: `22376c1`, temiz `repo/` checkout'u; `legacy/`, `joint/`, `diagonal/`.
- GPU değerlendirme: `58689f2`, temiz `evaluation/` checkout'u.
- Native uyumluluk kontrolü: `d63c175`, `proof/`; mevcut CUDA-ON/GCC12/SM89 binary'si.
- Bağımsız sonuç denetleyicisi: `33f5621`, `analysis/`.

Komut örüntüsü (tam yol değişkenleri yalnız bu deney köklerini işaret eder):

```sh
PYTHONPATH=src "$PILOT_PYTHON" scripts/collect_calibration.py \
  --assets "$P0_ROOT/assets" --output "$C1_ROOT/collection"
PYTHONPATH=src "$PILOT_PYTHON" scripts/prepare_calibration.py \
  --assets "$P0_ROOT/assets" --collection "$C1_ROOT/collection" \
  --legacy-prepared "$P0_ROOT/prepared" --method diagonal --output "$C1_ROOT/diagonal"
PYTHONPATH=src "$PILOT_PYTHON" scripts/evaluate_calibration.py \
  --root "$C1_ROOT" --old "$P0_ROOT" --condition diag2 --output "$C1_ROOT/result-diag2"
python scripts/summarize_calibration.py --root "$C1_ROOT" \
  --legacy-inventory "$P0_ROOT/prepared/inventory.json" --output "$C1_ROOT/summary.json"
```

Her çıktı dizini yeni olmalı; mevcut kanıtın üzerine yazılmaz. Yeniden üretim farklı yeni kökte
yapılmalı. Ağırlıklar, activations, pack'ler ve büyük ham sonuçlar Git'e eklenmez.
