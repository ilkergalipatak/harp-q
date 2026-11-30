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

## Fiziksel doğruluk

Mistral-7B-v0.1'in 32 katmanı, 224 projeksiyonu ve bütün 32.000 çıkış
logiti değerlendirildi; aktif KV GPU'da kaldı. İki panel × 12 ardışık
girdi. Her katmanda dört satırlık 3.584 olası sayfanın 472'si W6'ya
çıkarıldı. Up tabanı W4, diğer projeksiyonlar dondurulmuş prefix'lerinde.
Orijinal shard'lar, orijinal up W6 ve seçilmeyen down W8 dosyaları
ölçüm işçisinin model ağacında görünmez. Ortak model tensörleri ayrı
olarak 1.049.640.960 GPU baytı tutar; tam ağırlık matrisi açılmaz.

| Politika / panel | Maks. mutlak logit farkı | Maks. göreli L2 | Değişen sayfa kümesi / 384 | Yalnız sırası değişen / 384 | Değişen argmax / 12 |
|---|---:|---:|---:|---:|---:|
| Dinamik / WikiText | 1,62e−5 | 7,56e−7 | 0 | 22 | 0 |
| Dinamik / Shakespeare | 5,72e−5 | 3,43e−6 | 0 | 27 | 0 |
| Sabit / WikiText | 3,53e−5 | 1,45e−6 | 0 | 0 | 0 |
| Sabit / Shakespeare | 4,48e−5 | 2,51e−6 | 0 | 0 | 0 |

Sıra farkı, kümede kalıp enerji sıralamasında yer değiştiren sayfadır;
fazladan okuma veya farklı sayfa kullanımı değildir. Tablo iki metinde
uygulama eşdeğerliğini sınar, yeni bir perplexity testi değildir.

## Sıcak gecikme ve trafik: cache kazandırdı; seyrek erişim aynı bütçede kaybetti

WSL2 Ubuntu/ext4, fiziksel RTX 4090 GPU 0, sürücü 610.88, PyTorch
2.7.1+cu126; özel çekirdek CUDA 12.9, SM89, GCC 12, Release. 14 ayrı
işçide 336 tam ileri geçiş. Her hücre ve panelde 8 sıcak konum × 2 tekrar
= 16 saat; bunlar 16 bağımsız metin değil. Her sıcak adımda sayaçlar
manifestteki kayıtlarla eşleşti. Aynı politika ve girdiyle bütün paketli
kollardaki tüm logitler ve seçim sıraları birbirine bit bit eşit.

| Kalıcı GPU / RAM MiB ve erişim | WikiText ort. / p95 (ms) | Shakespeare ort. / p95 (ms) | Doğrudan dosya B/token | Ağırlık H2D B/token |
|---|---:|---:|---:|---:|
| 0 / 0 · seyrek | 4.330 / 4.462 | 4.412 / 4.450 | 4.973.920.256 | 4.860.149.760 |
| 512 / 384 · seyrek | 3.820 / 3.929 | 3.905 / 3.960 | 4.007.919.616 | 4.323.409.920 |
| 512 / 384 · sıralı | 2.173 / 2.308 | 2.143 / 2.186 | 4.415.815.680 | 4.323.409.920 |
| 512 / 384 · sabit | 1.927 / 1.982 | 1.912 / 1.989 | 4.011.917.312 | 4.325.441.536 |
| 2.048 / 768 · seyrek | 3.096 / 3.196 | 3.199 / 3.267 | 1.977.876.480 | 2.740.060.160 |
| 2.048 / 768 · sıralı | 1.343 / 1.394 | 1.332 / 1.425 | 2.385.772.544 | 2.740.060.160 |
| 2.048 / 768 · sabit | 967 / 985 | 975 / 983 | 1.978.400.768 | 2.738.749.440 |

Seyrek yol sıfır-cache'e göre ortalama/p95'i küçük bütçede %11–12,
büyükte %26,6–28,5 düşürdü: iki panelde de en az %10 kapısını geçti.
Ancak **hiçbir** panel/bütçede aynı kararları veren sıralı kontrolü veya
aynı bütçeli sabit seçimi geçmedi. Dinamik seyrek için ilk adım yaklaşık
9,4–9,8 s (kurulum hariç); yukarıdakiler TTFT değil. Sıfır/küçük/büyük
dinamikte PyTorch'un tüm çalışmadaki rezerve GPU belleği 1.126 / 1.638 /
3.148 MiB: bunlar cihazın toplam VRAM'i veya SSD–RAM–GPU kota toplamı değil.
Büyük dinamik kolda sıcak bir tokendaki 224 projeksiyonun 153'ünün
taban/prefix'i GPU'dan, 26'sının RAM'den, 45'inin dosyadan geldi; up
düzeltmelerinin ayrıca 59 MiB'si dosyadan GPU'ya ulaştı.

**Dış maliyet kontrolü.** Aynı sonraki girdilerle b6000 Q4_K_M, GPU + sekiz
CPU iş parçacığı: 11 GPU katmanında WikiText ort./p95 **61,98 / 63,24 ms**,
Shakespeare **63,20 / 66,18 ms**; 23 katmanda **32,76 / 38,00** ve
**31,63 / 32,15 ms**. Gerçek CUDA model tamponu 1.395,62 / 2.861,88 MiB;
CPU-mapped model tamponu 2.769,74 / 1.303,49 MiB. Dört süreçten önce de
GGUF'un **1.066.514 / 1.066.514** sayfası guest dosya cache'indeydi
(SHA-256 kontrolü dosyayı okur). Dolayısıyla aynı toplam fiziksel RAM'e
veya soğuk SSD'ye karşı hız karşılaştırması değildir. Karşılaştırma
yine de ölçeği gösterir: mevcut seyrek dosya baytları değişmezse, sadece
bu kısa kontrolün ortalama süresine sığmak 60,4–64,7 **GB/s** uygulama
okuması gerektirir; bu hesap bir SSD bant genişliği ölçümü değildir.

**Karar:** dondurulmuş kalite adayı korunuyor, bu senkron seyrek erişim
varsayılan yapılmıyor. Önce aynı toplam host/GPU bellek koşulunda zorunlu
prefix'lerin yeniden okunmasını azaltacak bir yerleşimi fiyatla; seçili
kısmın 59 MiB'sini iyileştirmek tek başına çok-GB taban trafiğini kaldırmaz.
Yeni bir yol güncel sıralı ve sabit kontrollere karşı ölçülmeden hız kazanımı
sayılmayacak. [Bağımsız WikiText kalite kapısı](MISTRAL_EQUAL_RESIDUAL_SWAP.md)
da hâlâ açık. Yeni model ailesine geçiş veya yayın düzeyi Pareto iddiası yok.

## Okuma maliyetinin açıklaması

Sıralı kontrolün isteği her token için 32 × 14 MiB = 448 MiB; dinamik
seyrekte 59 MiB. İkisinde de GPU'ya giden **düzeltme yükü** 59 MiB.
WikiText/Shakespeare'de seyrek okuma ortalama 11.042,5 / 11.770,6
bitişik dosya parçasına bölündü; sıralıda 32. Baytı azaltmak eşzamanlı
kodun çağrı sayısını azaltmıyor. Yolların toplam süre farkının tamamını
SSD'ye atfetmek de doğru değil: seçim, veri toplama, bütünlük kontrolleri,
H2D, hesap ve senkronizasyon saate dahil.

Sonradan yapılan iki iz hesabı (yeni donanım süresi değil):

- Her katman için önceki tokenın seçimini tutmak WikiText'te %35,45,
  Shakespeare'de %36,68 yeniden kullanım sağlar. Bunun için aynı yerleşimde
  ortak GPU bütçesinden 59 MiB ayırınca her sıcak adımda zorunlu dosya
  okuması 65.863.680 / 62.390.272 B (küçük/büyük) artar. Hatta bütün
  düzeltme istekleri isabet olsa bile bu özel değiş tokuş, token başına
  **3.997.696 / 524.288 B daha fazla** dosya okur. Başka bir yerleşim
  veya asenkron erişim için bu bir alt sınır değildir.
- Seçimi koruyup yalnız komşu boşlukları birleştirelim. Her katmanda
  en fazla 1,2× seçili bayt okunabiliyorsa her kapatılan boşluk bir parça
  kazandırır; en kısa boşlukları önce kapatmak bu modelin tam optimumudur.
  Buna rağmen ortalama en az **8.509 / 9.283** ayrı bitişik dosya parçası
  gerekir. Azalma yalnız %22,94 / %21,14. Bunlar fiziksel aralık sayısıdır,
  asenkron toplu gönderimin sistem çağrısı sayısı veya süresi değil.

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
mapfile -t pins < <(cut -c1-64 docs/evidence/mistral-packed-clock.sha256)
external_pin=dd2e9c5ed5facb3905adec0e059c2c0d2d9fcdedb0f07f4184d9c620ca8f23e0
"$py" scripts/audit_qcompact.py "$study" "$swap" "$anchor" "${pins[@]}"
"$py" scripts/audit_qcompact_external.py "$study/external" "$swap" "$external_pin"
```

Her yeni deney için yeni çıktı dizini gerekir; mevcut kayıtlar üstüne
yazılmaz. Sıfır-cache de GPU'da ortak model tensörlerini, canlı KV'yi ve
bir projeksiyonluk çalışma tamponlarını tutar. RAM kotası kalıcı sıkıştırılmış
projeksiyonlar içindir: host sürecinin tamamı için ayrıca 4 GiB cgroup ve
sıfır swap uygulanır. CUDA sonucu almak için Windows GPU numarasına
güvenilmez: yalnız bir CUDA cihazı ve seçilen fiziksel UUID doğrulanır.

Kanıt: WSL `qcompact.V3blrA`; 15 küçük [işçi fişi](evidence/mistral-packed-clock.sha256).
Ana denetimin Mac/WSL SHA-256'sı
`6d71dd8cbf92cb64e8cf0ea17f5c890ef9ef38dc54531b0d0ceaf41a9a7b2f24`,
ek kontrolün `b00fb7e211605221d7186984e0c19267aff57cc3a7b571733276cab6e17ed259`.
WSL genel Python 896/896 (SM89 dahil); Mac 871 geçti, 25 platform atlaması;
Mac native 13 geçti / 20 açık atlama. Ağırlıklar ve ham çıktılar Git'te yok.
