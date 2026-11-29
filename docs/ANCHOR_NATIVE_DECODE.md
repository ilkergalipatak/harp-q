# HQRA0001: tam Mistral native decode sınaması

Ön kayıt: [kaliteyi geçen](ANCHOR_BLOCK_SIGNAL.md) 224 B tablo ve aynı
manifest değiştirilmez. Aktif KV cihazda, batch 1. İlk adım eşlik; hız
ve toplam bellek karşılaştırması ayrı, [değişmeyen kapı](CROSS_FAMILY_DECISION.md).

- Yalnız gereken ayrı aşama dosyaları, WSL ext4 üzerinde gerçek O_DIRECT;
  eksik isteğe bağlı aşamada son mevcut **ardışık** önek, bozuk veride hata.
  Tam model doğrulamasında herhangi bir eksik aşama ölçümü geçersiz kılar.
  GPU'ya başlık/dolgu veya yoğun ağırlık değil yalnız sıkıştırılmış gövde gider.
- CUDA'da gruplu FP16 ölçeği ve 2-bit kodları çözerken FP32 dot product.
  Sentetik iki stripe, çoklu 128'lik sütun grubu, her dört önek ve hem
  tek-token hem çoklu-token girdi; NumPy yoğun referansla
  `atol=2e-4, rtol=1e-4`.
- Sabit Mistral promptu `[1,415,7212,349]`. Canlı native KV ile en çok
  dört greedy token (EOS'ta dur). Bağımsız referans, her adımda aynı tam
  geçmişi sıfır KV ile baştan hesaplarken önceki doğrulanmış PyTorch HQRA
  çözücüsünü kullanır. Her konumda 32.000 logit için `atol=rtol=0.002`,
  aynı argmax; 32 blokta KV cihazı ve uzunluğu, 224 projeksiyon sırası ve
  seçilmiş doğrudan okuma/H2D baytları doğrulanır.
- Bu ilk uygulamada GPU/ağırlık RAM önbelleği, hesap-I/O örtüşmesi veya
  p95 testi yok. İşletim sistemi sayacıyla görülen dosya blok okuması dahi
  fiziksel NAND ölçümü değildir. WSL'de toplam VRAM tavanı tanıksızsa
  sistem karşılaştırması yapılamaz.

## Gerçek model sonucu

**İki RAM sınırında da eşlik geçti.** Native süreçte iki özgün BF16 shard
dizini boş tmpfs olarak gizlendi. 32 blok, 224 projeksiyon, fiziksel RTX
4090 GPU 0. Sabit prompttan seçilen ID'ler iki çalışmada da
`[272, 3607, 354, 272]`; dört girdilik prefill ve üç tek-token decode.
Yerleşim yine blok 4 W4, blok 1 W8, kalanlar W6. Tek bir projeksiyon
yoğun FP32 ağırlık matrisine açılmadı: CUDA kodları doğrudan okuyarak
matris-vektör çarpımını yaptı. Token dizisinden daha güçlü kontrol:
her dört adımda tüm geçmişin 32.000 çıkışına karşı bütün argmax'lar
aynı, en büyük mutlak logit farkı **0,000020981**. İki native çıktının
ham dosyaları da bayt bayt aynı. Bu tek kısa üretimden yeni bir genel
dil kalitesi, uzun bağlam, hız ya da Pareto iddiası çıkarılamaz.

| İzole batch-1 native süreç | 2 GiB RAM | 4 GiB RAM |
|---|---:|---:|
| Cgroup RAM tepesi (B) | 1.331.650.560 | 1.332.563.968 |
| Swap sınırı / OOM / OOM-kill | 0 / 0 / 0 | 0 / 0 / 0 |
| PyTorch CUDA rezervasyon tepesi (B; toplam VRAM **değil**) | 1.151.336.448 | 1.151.336.448 |
| Bir tam ileri geçişin hizalı doğrudan dosya okuması (B) | 5.475.663.872 | 5.475.663.872 |
| Aynı geçişin sıkıştırılmış H2D yükü (B) | 5.343.543.296 | 5.343.543.296 |

Her geçişte uygulamanın 224 matris için açtığı aşama önekleri ayrı ayrı
denetlendi. İki koşuda da dört ileri geçişin her birinde
`/proc/self/io:read_bytes` farkı tam 5.475.663.872 B oldu. Bu, WSL ext4
sanal blok aygıtındaki süreç sayacı; fiziksel SSD/NAND veya PCIe analizörü
ölçümü değil. Dört geçişte toplam 21.902.655.488 B doğrudan paket okundu.
İlk dört konumdan son yedi konuma GPU KV **1.048.576 → 1.835.008 B**;
bütün 32 katmanın geçmiş anahtar ve değerleri decode ilerlerken korundu.
Eşlik kontrolündeki geçici KV tanık kopyaları benchmark davranışı değildir.

**Açılış ve bütünlük.** Orijinal iki shard yalnız çevrimdışı hazırlanırken
ve ayrı referans sürecinde gerekli. Native başlatıcı bunları açmıyor veya
checksum için baştan sona taramıyor. Paket projeksiyonları dışında kalan
67 BF16 tensörü (embedding, norm, çıkış) ayrı, SHA-bağlı 524.820.480 B
paketten yükleniyor; GPU'da FP32 olarak 1.049.640.960 B. Ortak paket mührü:
`29fac7cd33c7bb1bc0df6d39574736a5d455246683c63554f89c644bcc1e2b7c`.
Okuma yolu 16.056.320 B hizalı host çalışma alanı ile birer
59.637.760 B pinned host ve sıkıştırılmış GPU tamponu kullanıyor.
İlk kullanımda stripe kimliği, üst-aşama bağı, SHA, CRC32C ve dolgu;
sonraki her okumada tüm aşama dosyasının SHA'sı doğrulanıyor. Dosya
kimliğine veya dosyanın değişmediği varsayımına güvenilmiyor.

**İlk tanı koşusu kanıt değildir.** Eski başlatıcı yalnız ortak tensörleri
almasına rağmen iki özgün dosyayı bütünüyle hash'liyordu. Ayrıca geçmiş
listesi büyüdükçe ilk girdi listesi de büyümüş görünüyordu. Bağımsız
denetim bunu reddetti. Eski sonuçlar WSL deney kökünde ayrı kaldı;
yukarıdaki tabloda yalnız düzeltilmiş `isolated/` koşuları var.

## Kanıt ve tekrar

- WSL2, Ubuntu 26.04, ext4, sürücü 610.88, torch 2.7.1+cu126. Ağsız
  CUDA derleme: CUDA 12.9, GCC/G++ 12.4, CMake 3.28.3, açık
  `HARPQ_ENABLE_CUDA=ON`, SM89, Release, `harpq_anchor_fused` hedefi.
  Sentetik 8 diferansiyelin en büyük hatası 1,14×10⁻⁶. Ölçülen kütüphane
  `605d7004ac69babb3ef42580c1af3c3be7e13ad455f66d303359e05decfefe9d`.
- Dosyalar: WSL `$r/anchor-native.TVRyO7/isolated`, Mac
  `build/anchor-native-TVRyO7/isolated`. Tüm ham logitlere dayalı denetim
  iki makinede aynı SHA-256:
  `d0a53c1331908f5c3ef828b4e012ff8d0db4055a31bf6f1140ed2c5def4e366d`.
  Model/paket ağırlıkları Git'te yok. 657 taşınabilir test iki makinede de
  geçti; Mac native 13 geçti, 20 platform testi açıkça atlandı.
- Sıra: `prepare_anchor_shared.py` (çevrimdışı) → `check_anchor_cuda.py`
  → `run_anchor_decode.py oracle` (özgün shard ve KV'siz referans)
  → `run_anchor_decode.py native` (yalnız ortak paket + HQRA; iki ayrı
  süreç) → `audit_anchor_decode.py`. Yeni çıktı dizinleri kullan. Native
  süreçlerde geçici systemd kapsamıyla `MemoryMax=2G/4G`, `MemorySwapMax=0`;
  bubblewrap'ta iki kaynak dizinine boş tmpfs, GPU aygıtlarına erişim ve
  yalnız kanıt/geçici dosya dizini ile GPU kilidine yazma. Paylaşılan
  sayfalar/hazır dosyalar için bu bir soğuk açılış bellek deneyi değil.

**Açık kapı:** önce aynı doğrulanmış öneklerin bir kısmını sınırlı
RAM/VRAM'de tutarak 5,48 GB/adım yeniden okumayı azalt; hangi baytların
dosyadan, RAM'den ve GPU'dan geldiğini ayrı doğrula. Sonra Q4_K_M ile
eşit toplam RAM **ve** 2.560 MiB GPU istemci limitinde önceden belirlenmiş
iki-panel TTFT/ortalama/p50/p95 çalışması. WSL'de süreç VRAM'i `[N/A]`,
bu koşuda GPU tavanı doğrulanmadı; yerel Ubuntu SSH de yanıt vermedi.
[NVIDIA'nın WSL kılavuzu](https://docs.nvidia.com/cuda/archive/12.9.2/wsl-user-guide/index.html)
NVML sorgularının kısıtlı olduğunu belirtir; [MPS istemci bellek sınırı](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html)
için pozitif/negatif tahsis tanığı toplam sınıra kanıt olmalı. Başka
model ailesi veya yeni shard bu adımda kullanılmadı.
