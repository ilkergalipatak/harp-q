# HARP-Q — İlk gerçek model pilotu

Tarih: 2026-11-01. Durum: **P0 kalite-kontrol pilotu tamamlandı; native/offload pilotu henüz yapılmadı.**

## Sonuç ve araştırma kararı

Eğitilmiş TinyLlama-1.1B üzerinde mevcut kuantizerin bütün prefix'leri çalıştı ve finite çıktı
üretti. Bununla birlikte düşük-bit kalite rekabetçi değil: nominal 4-bit HARP-Q perplexity'si
17,5852; aynı model/veride basit statik RTN W4 kontrolü 11,5020. FP16 referans 10,3537.
8-bit HARP-Q referansa yakın, fakat bu düşük-bit problemini çözmüş sayılmaz.

Ölçüm öncesi belirlenen iki keşif eşiği değişmedi:

- Prefix 2: FP16'ya göre en fazla %20 PPL artışı. Gözlenen **%69,85; eşik aşıldı**.
- Prefix 4: FP16'ya göre en fazla %5 PPL artışı. Gözlenen **%1,73; bu eşik geçildi**.

Karar: mevcut C++/CUDA altyapısını koru; yeni scheduler/MoE optimizasyonundan önce temsilin
düşük-bit kalite açığını incele. Bu, HARP-Q fikrinin imkânsız olduğunun kanıtı değil; mevcut
kalibrasyonsuz referans kuantizerin bu model ve küçük veri kesitindeki sınırıdır. Q1 makale,
yenilik veya rakiplere üstünlük iddiası çıkarılamaz.

## Ne ölçüldü?

- Model: `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T`, revision
  `59f6f375b26bde864a6ca194a9a3044570490064`; safetensors, remote code kapalı.
- Veri: `Salesforce/wikitext`, `wikitext-2-raw-v1`, revision
  `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Test verisinin ilk sekiz ayrık 513-token penceresi; her pencerede 512 sonraki-token hedefi:
  toplam **4096 hedef**. Bağlam her pencerede sıfırlanır. Bu sonuç tam WikiText-2 benchmark
  perplexity'si değildir; model kartları veya başka makalelerin tablolarıyla doğrudan kıyaslanmaz.
- Metinle kalibrasyon yapılmadı. Validation split'inin ilk 128 token'ı gecikme prompt'udur.
- 154 attention/MLP Linear matrisi; toplam 1.100.048.384 parametrenin 968.884.224'ü,
  yani **%88,08'i** kuantize edildi. Embedding, LM head ve norm parametreleri FP16 kaldı.
- `128×128` tile, group128, değişmemiş dört sıralı 2-bit residual stage. Her matris için
  gerçek v2 manifest/index/pack yazıldı; bütün prefix'ler bütünlük kontrolünden sonra açıldı.
- Her koşul yeni süreçte çalıştı. Batch1, eager attention, FP16, TF32 kapalı, seed20261101.
  Gecikme: bir ısınma + üç ölçüm, 128 giriş/32 greedy çıkış token'ı; EOS erken durdurmaz.

## Ölçümler

PPL'de düşük değer daha iyi. Boyut sütunu **çalışma anındaki VRAM değildir**.
TTFT/ITL sütunları yalnız sıcak, senkronize forward+argmax süreleridir; yükleme/tokenizasyon
ve ölçüm dışı doğrulama işlemleri dahil değildir. Üç istek güvenilir kuyruk-gecikmesi analizi değildir.

| Koşul | PPL | Ağırlık boyutu muhasebesi (MiB) | TTFT medyan (ms) | ITL medyan / p95 (ms) |
|---|---:|---:|---:|---:|
| FP16 | 10,3537 | 2098,176¹ | 12,873 | 12,191 / 12,258 |
| HARP-Q p1 / nominal 2-bit | 1.439.700,0478 | 512,415² | 13,007 | 12,271 / 12,343 |
| HARP-Q p2 / nominal 4-bit | 17,5852 | 768,852² | 12,975 | 12,250 / 12,336 |
| HARP-Q p3 / nominal 6-bit | 11,4842 | 1025,290² | 13,044 | 12,294 / 12,388 |
| HARP-Q p4 / nominal 8-bit | 10,5331 | 1281,727² | 13,174 | 12,380 / 12,468 |
| Statik simetrik RTN W4 | 11,5020 | 726,613³ | 13,062 | 12,351 / 12,428 |

1. Gerçek FP16 parametre tensor payload'ı; tokenizer/config ve dosya zarfı dahil değil.
2. Gerçek seçili hizalanmış v2 pack'leri + tam dört-stage index/manifest + kuantize edilmeyen
   262.328.320 bayt FP16 parametre payload'ı. Kalan tensorlar için bağımsız safetensors zarfı,
   tokenizer/config dahil değil; tam bağımsız deploy edilebilir checkpoint boyutu değildir.
   Ham baytlar sırasıyla 537.305.696 / 806.199.904 / 1.075.094.112 / 1.343.988.320.
3. Paketlenmiş nibble + FP16 scale + kalan FP16 tensor payload **tahmini**: 761.909.248 bayt.
   RTN için gerçek bir container yazılmadı; hizalama/metadata hariç. Bu bir alt-seviye kontrol,
   GPTQ/AWQ değil ve eşit fiziksel baytlı güçlü-baseline Pareto deneyi yerine geçmez.

### Gerçek GPU/RAM kullanımı

Bu pilotta açılan kuantize ağırlıklar **yeniden dense FP16 tensorlara kopyalandı**. Bu yüzden
altı koşulun da GPU model parametre payload'ı aynı: **2.0489998 GiB**.

Altı koşulda ölçülen CUDA allocator peak değerleri de aynı:

| Faz | Allocated peak | Reserved peak |
|---|---:|---:|
| Kalite değerlendirmesi | 2,250384 GiB | 2,367188 GiB |
| Sıcak üretim ölçümü | 2,111868 GiB | 2,199219 GiB |

Driver/context belleği bu allocator sayılarına dahil değildir. Süreç RSS high-water değerleri
7.240.962.048–7.242.018.816 bayt aralığındadır; CPU model yükleme kopyaları dahildir ve bu
bir steady-state RAM-cache bütçesi değildir. Orijinal FP16 model indirmesi diskte ayrıca tutulur.

**Bunlar HARP-Q'nun sıkıştırılmış VRAM tasarrufu veya hızlanma sonuçları değildir.** Native
packet tüketimi, constrained VRAM/RAM, SSD bytes/token, H2D bytes/token, cold TTFT ve overlap
bu koşuda ölçülmedi. İlgili trafik alanları sıfır değil `null`, native execution bayrağı `false`.
Küçük zaman farkları bir kernel/quantization hızlanması olarak yorumlanamaz.

## Donanım ve doğrulama

- RTX 4090, 24564 MiB; driver580.178.04, profilde PCIe Gen4×16.
- AMD Ryzen 9 7950X, 16 core/32 thread; yaklaşık 62 GiB fiziksel RAM.
- Ubuntu host, kernel6.11.0-28; paketlerin bulunduğu `/dev/nvme0n1p4`, ext4 `rw,relatime`,
  Samsung SSD 980 PRO 2TB. Bu koşuda disk bant genişliği tekrar ölçülmedi.
- Python3.12.3, PyTorch2.7.1+cu126, wheel CUDA12.6, Transformers4.51.3, NumPy2.3.5.
  Sistem nvcc12.0.140 ayrıdır; yeni native kernel derlenmedi. Tam ortam `pilot-linux.lock`.
- Mac/Linux: 164 CPU testi, smoke ve iki golden kontrolü geçti. CUDA gate: NLL'nin bağımsız
  NumPy hesabıyla eşleşmesi, KV-cache/tam yeniden hesaplama token eşitliği ve v2 prefix1–4
  lineer hesap eşitliği geçti. Yeni native CTest çalıştırıldığı iddia edilmiyor.
- Ters çevrilmiş prefix sınır koşulu testi bozdu. Aynı saniyede aynı boyutla dosya restorasyonu
  Mac'te eski mutant `.pyc` bıraktı; bytecode incelemesi bunu doğruladı, açık yeniden derleme ve
  yeni cache diziniyle bütün testler geçti. Bu kaynakta bir prefix hatası değil test-artifact olayıdır.
- Altı sonuçta commit/env/token/inventory bağı, 4096 hedef, NLL→PPL hesabı, üç istek ve
  istek başına 31 ITL örneği ayrıca doğrulandı. Ölçümler sırasında büyük kanıt aktarımı yapılmadı;
  kısa ilerleme/log okumaları yapıldı. GPU clock kilidi/izole makine garantisi yok; hız iddiası yok.

## Kanıt ve yeniden üretim

Ölçülen kaynak: `8e97d2b9c6c0b7c52b838f849699d0f4bc004749`.
Komutlar ve baştan belirlenen eşikler: `SPEC_REAL_MODEL_PILOT.md`.

- Linux kökü: `/home/ilkergalipatak/harpq-model-pilot.XXprIs`.
- Mac küçük kanıt aynası: `build/model-pilot-evidence/` (Git dışında).
- `prepared/inventory.json`: model/data dosya SHA-256'ları, kapsam, her matrisin boyutları.
- `result-{fp16,p1,p2,p3,p4,rtn4}/result.json`: ham pencere kayıpları, sıcak üretim süreleri,
  çıktı token kimlikleri, gerçek allocator/RSS değerleri ve backend sınırları.
- `pilot-evidence-final.tar.gz` SHA-256 (iki makinede eşleşti):
  `781034f9774790241d1b0ad951b8df867ea94ed9d52fab8c657ef65d9747f06e`.
- Ölçüm source bundle SHA-256:
  `db057c1bfd3d05d751e2cd81b365ebfd93c1def066309d0cc3a0e09ba2f4afb1`.
- Girdi token dosyası SHA-256:
  `d717aa8cb6742fdac0ef9b2060d9c5dcfa6d25ff66e36affc14d20f54182d262`.

Ağırlıklar, pack'ler ve ham kanıt Git'e eklenmedi. İlk arşiv de korundu; son arşiv CPU bilgisini
ekler. Önceki Linux ana checkout/venv, başarısız borrowed-validation deneyinin kanıtları,
kullanıcının AGENTS.md değişikliği ve sonuçsuz-fikir olarak tutulan kongre dokümanı değiştirilmedi.

## Sıradaki çalışma

1. Bu pilot kesitini artık keşif verisi say; kalibrasyon için train, doğrulama için ayrık/fresh
   veri kullan. Düşük-bit hatayı katman/activation bazında lokalize et; nedenini peşinen varsayma.
2. Multi-prefix activation/Hessian-aware fitting/compensation adayını, değişmeyen mevcut
   referans ve güçlü kalibrasyonlu W4 kontrolüyle karşılaştır. Formatı sırf sonuç kötü diye değiştirme.
3. Kalite farkı anlaşılınca 7B ve genişletilmiş değerlendirmeye geç. Sonra device-resident
   aktivasyon sınırı, native model entegrasyonu ve iki gerçek bellek bütçesinde ölçümler.
4. Completion-aware residual scheduling hipotezini ablation ve ikinci donanımla sınamadan
   özgünlük/Pareto/Q1 iddiası yapma. P0 ölçümleri kongredeki fikir metnine eklenmedi.
