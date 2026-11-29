# Mistral ve Q4_K_M: gerçek model süreci ve soğuk dosya kabulü

Bu, dış hız sıralaması değil; dondurulmuş Mistral adayının ve gerçek
llama.cpp 14/33 offload kontrolünün geliştirme istemindeki sistem tanısı.
Model indirilmez. Kalibrasyon satırı 0, ortak geçmiş, batch 1, 16 giriş.
Özel dosyalarda sıfır yerleşik Linux sayfası, gerçek çocuk süreç ve
CUDA GPU UUID tanıklığı, 2/4 GiB cgroup, sıfır swap aranır. WSL'de
2.560 MiB istemci tavanının kanıtlanmasına hiçbir zaman izin verilmez.

**Uzun tanı ön kaydı:** İlk dört tokenlık soğuk koşularda Q4'ün 4 GiB'de
çok az ek dosya okuduğu görüldü. Bunun yalnızca üç sıcak adıma özgü
olup olmadığını sınamak için aynı geliştirme satırında dört yeni süreç,
ortak geçmişte 32 seçim, iki motor × iki bütçe. Özel kopyalar her
seferinde yeniden soğutulur. Birincil soru: Q4 4 GiB'de **31 sıcak
adımın her birinde** süreç `read_bytes` artışı ≤1 MiB kalıyor mu?
Maksimum, toplam ve eşiği geçen konumları sakla; eşiği aşan koşuyu
tekrarlayıp yerine koyma. HARP için bütün sıcak adımları önceki
doğrudan paket faturasıyla karşılaştır. İki motorun 32 seçimini eski
KV'siz/llama.cpp kontrollerinden gelen bağımsız argmax dizilerine bağla.
Olay alımı sırasındaki sayaçlar tanı içindir; sürelerden motorlar arası
sonuç çıkarma. NVMe fiziksel baytı veya başka metinlere genelleme yok.

## Sonuç: yoğun modelde darboğaz artık ölçülebiliyor

**4 GiB'de Q4_K_M'nin az okuması üç adımlık bir rastlantı değildi.**
RTX 4090 fiziksel GPU 0, WSL2 Ubuntu 26.04, kernel 6.6.87.2, sürücü 610.88,
Torch 2.7.1+cu126, WSL ext4; tek cihaz, batch 1, ek ısınma yok.
Tam Mistral-7B-v0.1, 32 blok, 16 girdi ID'si, her motora aynı sonraki
girdiler. HARP-Q: kalite kapısını geçen sabit tablo, dört doğrulama işçisi,
tek pinned staging, aktif KV cihazda. Kontrol: aynı Q4_K_M GGUF, llama.cpp
14/33 offload. Önce 4 × 4 seçim, sonra her bütçede motor sırası çevrilerek faz sayaçlı 4 × 4,
ardından 4 × 32 seçim. Aynı istemdeki tekrarlar bağımsız metin değildir.
Her koşu yeni süreç ve sıfır swap'a ayarlı yeni 2/4 GiB cgroup'dur.

| 32 seçimlik koşu | Sıcak adım başına medyan süreç okuması (B) | Sıcak toplam, 31 adım (B) | En büyük tek artış (B) |
|---|---:|---:|---:|
| HARP-Q, 2 GiB | 4.508.975.104 | 139.778.228.224 | 4.508.975.104 |
| Q4_K_M, 2 GiB | 2.419.597.312 | 75.023.319.040 | 2.427.854.848 |
| HARP-Q, 4 GiB | 2.433.875.968 | 75.450.155.008 | 2.433.875.968 |
| Q4_K_M, 4 GiB | 229.376 | 4.345.856 | 262.144 |

Bunlar token bildirimi alındığında gerçek model PID'sinin Linux
`/proc/PID/io: read_bytes` farklarıdır; ilk model yükleme ve ilk token
hariçtir. Ön okuma komşu aralığa kayabilir. Q4 4 GiB: 31/31 adımda
≤1 MiB, en çok 256 KiB. READY'de süreç zaten 4.370.317.312 B okumuştu;
prefill için ayrıca 2.450.264.064 B görüldü. Son tokenda cgroup dosya
belleği 3.837.030.400 B idi. Bu, 4 GiB'de sıcak ağırlıkların Linux dosya
önbelleğinden karşılanmasıyla uyumlu; GGUF'un GPU'ya tamamen sığdığı
anlamına gelmez. HARP'ta her iki bütçede 31/31 süreç artışı beklenen
doğrudan paket okumasıyla tam eşit. Bu gözlemde HARP **daha az okumadı**.

**Yalnızca paketleri yeniden sıralamak bu farkı kapatamaz.** Mevcut yoğun
model her adımda 224 projeksiyonun 5.343.543.296 B sıkıştırılmış gövdesine
bir kez ihtiyaç duyuyor. Yalnız mevcut doğrudan-okuma yolu ve kalıcı paket
havuzları için iyimser alt sınır = gövde − GPU kotası − RAM kotası (en az
0); başlık ve hizalama maliyetini bile hesaba katmaz. 512 MiB GPU ve
384 / 2.304 MiB RAM için sınırlar 4.404.019.200 / 2.390.753.280 B.
4 GiB koşusunda kusursuz paket yerleşimi bile ölçülen 2.433.875.968 B'den
en fazla 43.122.688 B (%1,77) silebilir. Bu bir cihaz veya model ailesi
sınırı değil: fiziksel temsil, başka bir önbellek, çalışma kümesi veya
hassasiyet değişirse hesap da değişir. Donmuş adayı değiştirmeden önce
ayrı bir geliştirme kolunda kaliteyi koruyarak **gereken baytı** azaltmayı
sınamak, yeni bir yerleşim aramasından daha anlamlı.

**Doğruluk ve bellek kararları ayrı.** 12 çocuk süreçteki 160/160 argmax
arşivdeki bağımsız 32.000 sınıflı skor satırlarına uydu (yeni tam logit
eşitliği iddiası değil). Her yüklemeden önce HARP için 743 dosyanın
1.464.992 sayfası, GGUF için 1 dosyanın 1.066.514 sayfası denetlendi:
yerleşik sayfa sıfır. Özel dosyalar bağımsız inode, salt okunur, SHA'lı;
beş özgün kaynak dizini modelden gizlendi. Bu **Linux sayfa önbelleği**
tanığıdır; Windows/VHDX önbelleği veya fiziksel NAND'ın soğukluğu değildir.

- 12/12 süreçte `oom=oom_kill=0` ve `memory.swap.max=0`; **12/12** koşuda
  `memory.events:max>0`. Önceki *hiç bellek baskısı yok* şartı hiçbirinde
  geçmedi. Bu sayaç, OOM sayısı değil, cgroup tavanı nedeniyle geri kazanım
  girişimlerini de kapsar. [Linux cgroup v2 bellek arayüzü](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory).
- Uzun Q4 2 GiB: `memory.max=2.147.483.648`, `memory.peak=2.147.749.888`
  (260 KiB aşım). **Sıkı tepe kapısı başarısız.** İlk denetçi bu koşuyu
  reddetti. Aynı ham kayıt korunarak gözlem ve kabul kararı ayrıldı;
  tolerans açılmadı, koşu tekrar edilmedi. Kalan 11 zirve ayarlı tavana eşit.
- Parent PID, Unix soketinin çekirdek gönderici kimliği ve model içindeki
  canlı CUDA bağlamı her koşuda fiziksel GPU 0'ı doğruladı. Fazlı sekizinde
  ayrıca canlı executable ve cgroup doğrulandı. WSL'de istemci VRAM sınırı
  **ölçülmedi**; yerel tavan isteği hem parent hem canlı C ABI'da reddedildi.
  Özel MPS sunucusunun CUDA tahsis sınırı ayrıca gerçek süreçte sınanmalıdır;
  bu dahi donanımdaki tüm VRAM'in bağımsız ölçümü değildir.
  [NVIDIA MPS arayüzü](https://docs.nvidia.com/deploy/mps/610/appendix-tools-and-interface-reference.html).

## Tekrar ve devir

WSL: `$r/anchor-admit.FKCAXB`; Mac: `build/anchor-admit-FKCAXB`.
İki orijinal shard'ın boyut ve SHA'ları `src/harpq/mistral_spec.py`'deki
revizyonla yeniden eşleşti; yeni indirme yapılmadı. Özel HARP dosyaları
6.000.597.876 B, GGUF 4.368.439.488 B; Git'e konmaz. WSL–Mac denetim
SHA-256 `26bae7acc62168c909bee4737ea53df19436c49e53452ced74f9aa14a18ffe96`.

1. `scripts/anchor_private_weights.py NEW_WEIGHTS PACKS SHARED QUALITY TABLE GGUF`
   sabit seçimin bağımsız özel kopyasını bir kez kurar. Yeni bir makinede
   inode/zaman mühürü değişir; yeni mühür SHA'sını o koşudan önce kaydet.
2. `g++ -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC scripts/anchor_client_witness.cpp -ldl -o "$BIN/libclient.so"`.
   [Önceki kontrol](ANCHOR_CLOCK.md) ile aynı llama.cpp kitaplıklarına:
   `g++ -std=c++17 -O2 -DHARPQ_ANCHOR_ADMISSION -I"$TREE/include" -I"$TREE/ggml/include" scripts/llama_prefix_control.cpp -L"$LLAMA_BIN" -L"$BIN" -Wl,-rpath,'$ORIGIN' -lclient -lllama -lggml -o "$BIN/wire-control"`.
   WSL tanık kütüphanesi / kontrol kimlikleri denetçi kodunda sabit.
3. Kaynak kökünden `bash scripts/anchor_client_scope.sh` argümansız
   çağrıldığında kullanımını verir. `PYTHON`, `TMPDIR`, CUDA/runtime
   kütüphane yolları ve `CUDA_VISIBLE_DEVICES` (tek fiziksel GPU 0 UUID)
   çalıştırmadan önce ayarlanır. Özel scratch, boş çıktı üst dizini ve
   GPU kilit dizini mevcut olmalı. `identity` gerçek GPU ve süreci tanır;
   `cap` yalnız native Linux'ta önceden, doğru UUID ile yapılandırılmış
   özel 2.560 MiB MPS sunucusunda çalışır. Kontrol ayarlarını değiştirmez;
   mevcut istemci, yanlış PID/UUID veya belirsiz sunucu varsa durur.
4. `PYTHONPATH=src:scripts python scripts/audit_anchor_admission.py ROOT OLD_WIRE_ROOT PACKS SHARED QUALITY TABLE CAL`
   bu WSL deneyini model ağırlıkları olmadan yeniden denetler (manifestler,
   tablolar, küçük eski oracle dizileri ve deney kayıtları gerekir).
   Native kanıt için ayrı makine kimliği, mühür ve kütüphane referanslarını
   önceden bağla; bu denetçide WSL'ye kabul edilmiş gibi davranma.

WSL: 690/690 Python testi geçti. Mac: 689 geçti, gerçek CUDA testi
gerekçesiyle atlandı; native CTest 13 geçti, 20 platform testi atlandı.
Sayılara CPU'nun GPU testini geçtiği anlamı verilmez.

Resmî 1.536 süreçlik kör hız programı açılmadı. Eski Ubuntu SSH bağlantısı
zaman aşımına uğradı. Native istemci tavanı, gözlenen gerçek tepe bellek ve
iki bütçede karşılaştırılabilir uçtan uca gecikme doğrulanmadan klasik
Transformer veya tam MoE'ye başarı aktarımı yapılmaz.
