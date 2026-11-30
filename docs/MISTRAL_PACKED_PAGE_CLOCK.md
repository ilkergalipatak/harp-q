# Kısıtlı GPU/RAM ile tam Mistral ve seçili sayfalı GEMV

Ön kayıt: [eş-bütçeli takastaki](MISTRAL_EQUAL_RESIDUAL_SWAP.md) dört down
katmanı (1,24,29,30), 472 up sayfası, kanal düzenleri ve statik kontrol aynı.
Yeni model/veri yok. İki önceki doğal panelin ilk penceresinin ilk 12 ID'si;
batch 1, GPU'da sürekli KV. Her panel/yol için iki ayrı süreç tekrarı, ikinci
turda kol ve panel sırası ters. İlk dört tek-token konumu prompt/ısınma;
4..11 konumlarında aynı sonraki girdiler öğretmen zorlamalı. İlk konum ve
gerçek model/cuda açılışı sıcak ortalama/p95 ile karıştırılmaz.

* Ortak projeksiyonlar kompakt koddan CUDA GEMV; up, W4 bağlı ana paketten
  ve yalnız mevcut W6 düzeltme sayfalarından tek bir satır indirgemesi yapar.
  GPU'da geçici FP32 ağırlık matrisi yoktur. Dinamikte karar mevcut SiLU
  gate enerjisiyle, up açılmadan alınır.
* Bütçeler yalnız kalıcı sıkıştırılmış ağırlıklar için: (512 GPU,384 RAM)
  ve (2.048 GPU,768 RAM) MiB; sıfır-cache bütçesiz karşılaştırma. Ortak
  embedding/norm/head, KV, katalog, geçici staging ve çalışma alanı
  ayrıdır. Cache ilk istekle dolar, paneller arasında içerik temizlenir.
* Dinamik seyrek: O_DIRECT ile yalnız seçili 4 KiB sayfalar. Dinamik sıralı:
  aynı seçim, her katmanda 14 MiB bitişik O_DIRECT, GPU'ya yalnız seçili
  472 sayfa. Sabit: kalibrasyonun 472 sayfası ilk seçili okumada kabul
  edilince kalıcı GPU'ya; bu 59 MiB ortak GPU-cache bütçesinden düşer.
  Karşılaştırma soğuk istek sayısını, sıcak dosya/H2D baytlarını, RAM/GPU
  isabetlerini ve senkronize duvar saatini raporlar. Büyük OS cache'ini
  veya tam-VRAM tavanını varsayma.
* Her metin/politika için bağımsız tek-token FP32 yoğun tanık. Her konumun
  logits'inde max abs ≤0,003, göreli L2 ≤1e−4 ve aynı argmax; her katmanda
  aynı **sayfa kümesi**. Yalnız sıralama farkı ayrıca sayılır. Packed kolların
  birbirleriyle aynı politikada bit düzeyinde eşleşmesi gerekir. Gerçek küme
  farkı bulunan yerde eski arşivle tam politika eşitliği iddiası yoktur.
* Hız taraması: iki bütçede ve iki panelde sıcak ortalama ve p95 sıfır
  cache'den en az %10 düşük mü? Dinamik seyrek, aynı bütçeli sıralı ve
  sabit kontrolün de her iki metriğini iyileştiriyor mu? 16 sıcak konum/
  hücre/panel tanımlayıcı pilot; dış motor üstünlüğü veya genel p95 değil.

**Ek tanı, ana kapılardan ayrı.** İlk sıfır-cache sonucu görüldükten sonra
ve bu dış süreler açılmadan: aynı mevcut llama.cpp b6000 Q4_K_M, aynı
iki 12-token girdi, her konumda tek-token decode, aynı GPU ve 4 GiB
guest cgroup/swap=0. Küçük/büyük için sabit 11/23 katman: CUDA model
tamponunun ortak HARP ağırlıkları + ilgili cache kotasını aşmadığını
günlükten doğrula. HARP sabit GPU embedding/head kullanırken dış motor
bazı ağırlıkları CPU'da mmap ile çalıştırır; toplam RAM/VRAM eşitliği
veya eşit OS önbelleği iddiası yok. CPU'da logits argmax, HARP'ta
GPU'da argmax; kütüphane senkronizasyonları duvar saatine dahildir.
İki ayrı süreç tekrarı, ikincide panel ve katman sırasını ters çevir.

## Tekrarlama

Mevcut [eş-bütçeli paket](MISTRAL_EQUAL_RESIDUAL_SWAP.md) ile mühürlenmiş
iki ID dizisi kullanılır. Alanlar: `r` deney kökü, `study` boş ve özel
çalışma alanı (kaynak kodu `$study/src`), `swap` önceki paket ve paneller,
`lang` dondurulmuş kanal sıraları, `anchor` HQRA deposu, `shared` ortak
BF16 dosyaları, `crc` doğrulanmış native CRC32C kütüphanesi, `assets`
sabit llama.cpp ve GGUF deposu. Yalnız fiziksel GPU 0'ın tam UUID'siyle
CUDA maskesi; WSL2 ext4 (DrvFS değil), mevcut bağlı toolchain, batch 1.
Sistem geneli dosya cache'i temizlenmez. Gözlenen dosya baytı kullanıcı
sürecinden başarılı O_DIRECT okumasıdır; fiziksel NAND sayacı değildir.

```sh
cd "$study/src"
export PYTHONPATH="$PWD/src:$PWD/scripts"
bash scripts/build_qcompact_wsl.sh "$study" "$debs" "$cmakedir"
kernel="$study/build/native/cuda/libharpq_anchor_fused.so"
args=("$r" "$study" "$swap" "$lang" "$anchor/packs" "$shared" "$crc" "$kernel")
"$py" scripts/launch_qcompact.py oracle "${args[@]}"
"$py" scripts/launch_qcompact.py clock "${args[@]}"
bash scripts/finish_qcompact_wsl.sh "$r" "$study" "$swap" "$assets" "$py"
# pins: oracle, 7 ilk-tur işçisi, 7 ters-tur işçisi (başlatıcı sırası).
"$py" scripts/audit_qcompact.py "$study" "$swap" "$anchor" "${pins[@]}"
"$py" scripts/audit_qcompact_external.py "$study/external" "$swap" "$external_pin"
```

Her yeni deney için yeni çıktı dizini gerekir; mevcut kayıtlar üstüne
yazılmaz. Sıfır-cache de GPU'da ortak model tensörlerini, canlı KV'yi ve
bir projeksiyonluk çalışma tamponlarını tutar. RAM kotası kalıcı sıkıştırılmış
projeksiyonlar içindir: host sürecinin tamamı için ayrıca 4 GiB cgroup ve
sıfır swap uygulanır. CUDA sonucu almak için Windows GPU numarasına
güvenilmez: yalnız bir CUDA cihazı ve seçilen fiziksel UUID doğrulanır.
