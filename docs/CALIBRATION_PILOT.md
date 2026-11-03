# HARP-Q — Düşük-bit kalibrasyon pilotu C1

Tarih: 2026-11-03. Deney sözleşmesi: `SPEC_CALIBRATION_PILOT.md`.
Durum: **RTX 4090 pilotu tamamlandı; C1 kabul eşiği geçti, aday opt-in kaldı.**

## Sonuç ve karar

Nominal 4-bit diagonal-joint aday, aynı fiziksel paket ve kod/ölçek bütçesinde eski HARP-Q'ya
göre PPL'yi validation'da **%33,47**, yeni test kesitinde **%34,10** düşürdü. Ancak basit RTN4
kontrolünden hâlâ sırasıyla **%3,33 / %3,78 daha yüksek PPL** üretiyor. Bir rakip üstünlüğü,
yenilik veya Q1 yeterlilik iddiası yok; varsayılan kuantizer değiştirilmedi.

PPL'de düşük daha iyi. Her sütun kendi içinde eşleştirilmiştir; P0'ın test0–7 değerleri bu
tablonun test8–15 değerleriyle doğrudan karşılaştırılamaz.

| Koşul | Validation0–7 PPL | Yeni test8–15 PPL |
|---|---:|---:|
| FP16 | 7,8809 | 14,2228 |
| Eski HARP-Q p2 / 4-bit | 13,5357 | 24,6430 |
| Statik RTN4 | 8,7150 | 15,6487 |
| Joint, aktivasyonsuz p2 / 4-bit | 9,8076 | 18,0940 |
| Diagonal-joint p1 / 2-bit | 55.451,6114 | 58.614,8476 |
| Diagonal-joint p2 / 4-bit | 9,0049 | 16,2399 |
| Diagonal-joint p3 / 6-bit | 8,3744 | 14,9729 |
| Diagonal-joint p4 / 8-bit | 7,9858 | 14,3227 |

Önceden belirlenen %5 p2 iyileşme eşiği iki split'te de geçti. P4, FP16'dan %1,33 / %0,70
daha yüksek PPL ile %5 yüksek-prefix sınırı içinde kaldı. Bütün prefix'ler finite; **2-bit
base kaliteli değil**, yalnız yürütülebilirlik koşulunu karşılıyor. Residual gelmediğinde
modelin faydalı yanıt vereceği iddia edilemez. `summary.json` ve bağımsız Mac tekrarı aynı kararı verdi.

Aktivasyonsuz ablation tek başına eski p2'ye göre %27,54 / %26,58 PPL düşüşü sağladı. Diagonal
enerji ağırlığı bunun üzerine %8,18 / %10,25 ek düşüş getirdi. Bu sonuç, hem ortak prefix
uydurmanın hem giriş bilgisinin bu pilotta faydalı olduğunu destekliyor; tam nedensel mekanizma
ve başka modele genelleme kanıtı değil.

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

Kalibrasyon örneklerindeki **yerel çıktı hatası / eski p2 hatası** medyanları:

| Aday | Attention | MLP |
|---|---:|---:|
| Joint, aktivasyonsuz | 0,5602 | 0,4808 |
| Diagonal-joint | 0,2547 | 0,4452 |

İki adayda da 154/154 matriste yerel çıktı hatası azaldı. Diagonal ağırlık özellikle attention
girişlerinde fayda sağladı. Buna karşın salt ağırlık MSE'si joint adayda daha düşük: eskiye oran
attention/MLP medyanı 0,4574/0,4746; diagonal adayda 0,5365/0,4936. Dolayısıyla ağırlık MSE'sinin
tek başına model kalitesini sıralamak için yeterli olmadığı bu deneyde de görülüyor.

Validation kategori kontrolleri: yalnız attention eski-p2 iken PPL 9,5356; yalnız MLP eski-p2
iken 9,5586; ikisi birlikte 13,5357, FP16 ise 7,8809. Kalite kaybı tek bir kategoriye indirgenemiyor;
FP16 teacher girdilerindeki yerel hatalar, kuantize modelde biriken hidden-state etkilerini kapsamaz.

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

FP16, eski p2, RTN4, joint p2 ve diagonal p1/p2/p3/p4 birlikte raporlandı. Attention-only ve
MLP-only eski p2 kontrolleri yalnız validation'da ölçüldü; etkileri birbirine toplanmaz.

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

## Boyut, bellek ve gecikme sınırları

Eski/joint/diagonal p2'nin seçili fiziksel pack toplamı aynı: **537.788.416 bayt**; hizalama
öncesi codec packet payload'ı aynı: **514.842.944 bayt**. Kod+ölçek kapasitesi değişmedi.
Tam index/manifest ve kuantize edilmeyen 262.328.320 bayt eklenince eski p2 806.199.904,
joint p2 806.199.884, diagonal p2 **806.199.925 bayt**. 20/21 bayt fark, JSON içeren index'teki
CRC değerlerinin yazı uzunluğu gibi metadata boyutundan gelir; ek model parametresi değildir.
Tam bağımsız deploy checkpoint'i/safetensors zarfı dahil değildir.

Diagonal p1/p2/p3/p4 toplamları sırasıyla 537.305.717 / 806.199.925 / 1.075.094.133 /
1.343.988.341 bayt. RTN4 için yeni fiziksel container yazılmadı; P0'daki aynı nibble+FP16 scale
hesabının kalan FP16 tensorlarla tahmini 761.909.248 bayt. Bu nedenle RTN karşılaştırması
**eşit fiziksel baytlı** üstünlük deneyi değildir. HARP-Q p2 nominal4 bit olsa da, group128'de
iki FP16 scale dahil ham ağırlık maliyeti4,25 bit; RTN'de tek scale ile4,125 bittir.

Sekiz koşulda GPU parametre payload'ı aynı: **2.200.096.768 bayt**. Parametrelerin %88,08'i
offline kuantize edildi; embedding/LM head/norm FP16 kaldı. Gerçek CUDA allocator peak'leri
de bütün koşullarda aynı:

- Kalite fazı allocated/reserved: 2.416.330.752 / 2.541.748.224 bayt.
- Üretim fazı allocated/reserved: 2.267.600.896 / 2.361.393.152 bayt.
- Süreç RSS high-water: 7.239.327.744–7.240.916.992 bayt; yükleme kopyaları dahil,
  steady-state RAM-cache bütçesi değil. CUDA driver/context allocator sayılarının dışında.

Gecikme yalnız sıcak, senkronize forward+argmax; yükleme/tokenizasyon dahil değil. Her koşul
yeni süreçte, batch1, prompt128/çıktı32, bir ısınma + üç ölçüm; toplam24 ölçülmüş istek.
Eager attention, FP16, TF32 kapalı, seed20261101, PyTorch thread8. CPU paket hazırlığı bitmeden
bu sekiz koşul başlatılmadı. Ölçüm sırasında yalnız kısa kayıt/JSON okumaları yapıldı; GPU clock
kilidi/işletim sistemi izolasyonu yok. Küçük farklar hızlanma iddiası olarak yorumlanamaz.

| Koşul | TTFT medyan ms | ITL medyan / p95 ms |
|---|---:|---:|
| FP16 | 12,903 | 12,219 / 12,284 |
| Eski p2 | 13,038 | 12,272 / 12,333 |
| RTN4 | 12,950 | 12,262 / 12,331 |
| Joint p2 | 12,985 | 12,281 / 12,375 |
| Diagonal p1 | 13,050 | 12,309 / 12,536 |
| Diagonal p2 | 12,955 | 12,289 / 12,365 |
| Diagonal p3 | 12,924 | 12,198 / 12,261 |
| Diagonal p4 | 12,997 | 12,286 / 12,365 |

## Ortam ve doğrulama

- TinyLlama-1.1B: `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T`, revision
  `59f6f375b26bde864a6ca194a9a3044570490064`.
- WikiText: `Salesforce/wikitext`, config `wikitext-2-raw-v1`, revision
  `b08601e04326c79dfdd32d625aee71d232d685c3`. Safetensors/local assets, remote code kapalı.
- RTX4090/24564MiB, driver580.178.04; Ryzen9 7950X, yaklaşık62GiB RAM; Ubuntu/kernel6.11.0-28;
  ext4 `/dev/nvme0n1p4`, Samsung980PRO2TB. SSD/H2D bant genişliği bu koşuda tekrar ölçülmedi.
- Python3.12.3, PyTorch2.7.1+cu126 (wheelCUDA12.6), Transformers4.51.3, NumPy2.3.5;
  `requirements/pilot-linux.lock`. Sistem nvcc12.0.140 ayrı; yeni kernel derlenmedi.
- Mac ve Linux **174 CPU testi**, smoke ve iki golden kontrolü geçti. Yeni davranışlar için
  test-öncelikli ilerleme; 16-kod çiftinin bağımsız exhaustive optimum kontrolü, deterministik
  ölçekler, padding/zero/invalid input, bütün prefix codec/matmul ve iki-split sonuç kapısı var.
- Fitter'ın kabul koşulu ters çevrildiğinde sentetik iyileşme testi beklendiği gibi başarısız
  oldu. Kaynak geri yüklendi, ayrı bytecode cache ile tam test paketi yeniden geçti.
- CUDA gates: bağımsız NLL oracle, KV/full-context eşitliği, train ikinci-moment/hook kontrolü,
  dört prefix'in birebir FP16 yüklenmesi ve finite tiny-model logits geçti.
- Gerçek q_proj/down_proj, iki aday, dört prefix: mevcut native CUDA binary'sinde **16/16**
  karşılaştırma geçti (`rtol=atol=2e-4`). Maksimum mutlak fark joint: 2,146e-6; diagonal: 1,431e-6.
  Binary SHA-256: `5ded08c0fd9b5de29e5f6f8c1e51e88e647beb2596eb82b6b79db46918e0a23f`.
  CMake: CUDA **ON**, SM89, GCC/G++12; delivery source `1f4c725`, native/CMake Git nesneleri
  güncel kaynakla aynı. Bu tur yeni tam native CTest koşusu veya tam-model native inference yok.
- NLL→PPL, kaynak/token/collection/inventory hash bağı, sekiz koşulun eksiksizliği ve bütün
  prefix'lerin physical/logical byte eşitliği Linux'ta ve Mac'te bağımsız doğrulandı. Üçer
  isteğin token eşitliği, 31 ITL/istek ve medyan/p95 hesapları ayrıca kontrol edildi.
- Profiler ilk komutta eksik `PYTHONPATH` nedeniyle çalışmadı; doğru komutla geçti. Bu bir GPU
  test hatası değildi; ilk hata kaydı da arşivde tutuldu. Test sonunda aktif GPU işi kalmadı.

## Kaynak ve yeniden üretim

Linux deney kökü: `/home/ilkergalipatak/harpq-calibration.kDmHUl`.
P0 assets/venv/paketleri `/home/ilkergalipatak/harpq-model-pilot.XXprIs` altında salt okunur kullanılır.

- Toplama: `3a99a7f`, `collection/`; bütün train girdi/ikinci-moment ve token SHA-256'ları.
- Fitter ve paket hazırlama: `22376c1`, temiz `repo/` checkout'u; `legacy/`, `joint/`, `diagonal/`.
- GPU değerlendirme: `58689f2`, temiz `evaluation/` checkout'u.
- Native uyumluluk kontrolü: `d63c175`, `proof/`; mevcut CUDA-ON/GCC12/SM89 binary'si.
- Bağımsız sonuç denetleyicisi: `33f5621`, `analysis/`.

Mac kanıt aynası: `build/calibration-evidence/` (Git dışında). `calibration-evidence.tar.gz`
SHA-256 iki makinede aynı: `fb3474d09740f4816fd57b2d0d04dff0691a373c7178f4f86bd571feedd637de`.
Analiz kaynak bundle SHA-256: `63d45189b941e6a32c6f78ab64fc8608cc67d5a8532bb6ecebe61327d666a0f3`.
Arşiv model ağırlığı/pack/tam aktivasyon dizileri içermez; küçük sonuçlar, token pencereleri,
env/CMake/test kayıtları ve inventory hash'leri içerir. Mac/Linux summary dosyaları byte-identical.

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

## Sıradaki araştırma kapısı

1. Adayı opt-in tut; bu iki küçük kesiti artık görülmüş keşif verisi say. Daha geniş ve ayrık
   değerlendirme, kalibrasyon örneklemi tekrarı ve GPTQ/AWQ gibi güçlü kalibre W4 karşılaştırması
   için yeni protokol dondur. RTN açığı kapanmış gibi davranma; 7B'ye kör ölçekleme yapma.
2. Full-covariance/compensation ve çok-prefix hedefini mevcut format altında ayrı ablation ile
   araştır. İşaret aralığı/bias ve 2-bit base sorunu açık kaldı; codebook/format veya minimum
   servis prefix'i değişecekse açık mimari karar ve yeni testler gerekir.
3. Kalite yeterliliği kurulunca device-tensor native model entegrasyonu, iki gerçekten kısıtlı
   bellek bütçesi, güçlü sistem baseline'ı ve ikinci donanım. Bu pilot bu aşamaları tamamlamadı.

P0 sonuçları, önceki başarısız deneyler, kullanıcının AGENTS.md değişikliği ve sonuçsuz-fikir
olarak tutulan kongre metni korundu. Push/merge veya varsayılan etkinleştirme yapılmadı.
