# Mistral: HARP-Q ile llama.cpp için aynı token saati

Bu araç, **kullanıcıya ulaşan tokenı** ölçer. [Sistem karşılaştırmasının
ölçütleri](CROSS_FAMILY_DECISION.md) değişmedi. WSL'deki geliştirme
koşuları bu ölçüm yolunu doğrular; sürelerden sistem üstünlüğü çıkarılmaz.

## İki saati nasıl eşledik?

- Batch 1. Her istek yeni süreçte. Üst süreç aynı monoton saati
  kullanarak model sürecinin başlatılmasından **hemen önce** zamanı alır.
  Süreç bir `READY` satırı, ardından her token için anında flush edilen
  bir satır gönderir. TTFT, ilk token satırının üst süreçte alınma
  zamanı eksi başlatma zamanı; decode aralıkları ardışık alımlar
  arasındadır. Model açılışı, çalışma zamanı yüklenmesi, prefill ve
  ilk seçim TTFT'ye dahildir. İstem önceden tokenlaştırılmış;
  tokenizer, ağ ve servis kuyruğu dahil değildir.
- Çocuk süreç de her token için son beslenen ID'yi, argmax'ı ve gönderme
  saatini kaydeder. Bir token alındığında sonraki token zaten üretilmişse,
  bu kayıt canlı teslim kanıtı olarak kabul edilmez. Zamanlamanın içine
  ham logit dosyası yazma veya KV içeriğini klonlama sokulmaz. HARP-Q
  çalışırken paket bütünlüğü kontrol edilmeye devam eder; önekler, kaynak
  ve bayt makbuzları ile son KV şekli son token gönderildikten sonra
  ayrıca denetlenir. Alt süreç hataları ve kısmi akış gizlenmez.
- **Serbest geçmiş:** 16 prompt ID'si, ardından yalnız motorun kendi
  seçimi geri beslenir. **Ortak geçmiş:** aynı prompt, sonraki adımlarda
  iki motora da aynı gerçek metin ID'leri verilir. Her ikisinde de tahmin
  kaydedilir. Üretimde model EOS seçtiğinde durulur; ortak geçmişte model
  EOS tahmin etse de sonraki gerçek ID EOS değilse devam edilir. Referans
  EOS'u veya üst sınır geldiğinde durulur. İki deney birbirine karıştırılmaz.
- Dış kontrol: aynı doğrulanmış GGUF ve sabit llama.cpp
  `4762ad7316dcdec20016ab5985fb46a27902204d`. [Önceki yerel hibrit
  kontrolde](BLIND_DENSE.md) olduğu gibi 14/33 katman GPU'da; geri kalan
  CPU'da. Bu, kalite deneyindeki 33/33 offload değil. HARP-Q kalite tablosu,
  512 MiB GPU ve 384/2.304 MiB RAM ağırlık kotaları
  [önceki deneyle](ANCHOR_RESIDENCY.md) aynı. Zamanlanan yolda özgün BF16
  shard dizinleri boş tmpfs; aktif KV GPU'dan çıkmaz.

## Sekiz kısa GPU denemesi

WSL2 Ubuntu 26.04/ext4, RTX 4090 GPU 0, sürücü 610.88, HARP Torch
2.7.1+cu126, CUDA 12.9 SM89 kernel; yeni model veya shard indirilmedi.
Yalnız eski kalibrasyon panelinin 0. satırı. 16 prompt ID'si, en çok
4 çıktı; motor × geçmiş × 2/4 GiB **gerçek** host cgroup; sıfır swap.
Özel GPU limiti yok, ağırlıkların dosya sayfaları soğukluğu kanıtlanmadı.
Tam olarak bu nedenle bağımsız denetimin hız kararı `ineligible`.
Gerçek ana panel çalıştırılmadı.

| Dört tahmin (her iki host sınırında) | HARP-Q | llama.cpp Q4_K_M |
|---|---|---|
| Ortak geçmiş | 28713, 4397, 28723, 415 | 28713, 4397, 28723, 415 |
| Serbest geçmiş | 28713, 4397, 28723, **13** | 28713, 4397, 28723, **415** |

Ortak geçmişte son adıma giren ID **842**, serbest geçmişte **28723**.
Bu küçük örnek bir kalite kıyaslaması değildir. Sekiz koşunun 32
seçiminin her biri, **kendi** motorunun bağımsız puanlayıcısıyla eşleşti:
HARP için KV olmadan tam geçmişi baştan kuran yoğun paket referansı;
llama.cpp için eski, değiştirilmemiş, SHA-bağlı hibrit incremental
puanlayıcı. 16 bağımsız 32.000'lik skor satırının tümü finite;
zamanlanan motorların yalnız argmax'ı aktarılır, logit eşitliği iddia edilmez.
Üst süreçte 8 ilk-token ve 24 canlı decode aralığı doğrulandı. İlk dört
seçimi görmek 32-token sistem testini geçmiş sayılmaz.

## Asıl deney: istekler ve sıra donduruldu

İki doğrulanmış WikiText/Shakespeare panelinin her birinden önceden sabit
çift numaralı 32 satır. Prompt ilk 16 ID; ufuk 32, ortak geçmiş için
en çok sonraki 31 ID, serbest yol bu ID'leri almaz. Her panel ×
bütçe × geçmiş × tekrarda 16 çiftte önce HARP, 16 çiftte önce llama.cpp.
Üç tekrar; her çiftin iki motoru bitişik. Toplam **768 çift,
1.536 ayrı süreç**. Kayıtlar hız sonucu görülerek seçilmez. Hiçbir
başarısız koşuyu sessizce değiştirme; OOM/erken EOS/ölçüm kusuru kalır.
`freeze_anchor_clock.py` yalnız panel ve mühürü okur. Tam sıra, her
isteğin SHA-256'sı ve bellek ayarları WSL ve Mac'te aynı:
`343845dcd259f19357a1e147d47f012cfe4346180eeced2994070bfd239a4cc5`.

**Resmî zamanlamadan önce:** yerel Linux, aynı iki cgroup, özel MPS
2.560 MiB GPU istemci sınırı ve her iki gerçek istemcide tahsis tanığı;
yalnız deneye ait dosya kopyalarında cold-page/mincore kontrolü.
WSL ebeveyni bu koşulları sağlamaz ve resmî çalıştırıcı değildir.
Karşılaştırmayı panel, bütçe ve geçmiş türü başına ayrı yap;
eşlenik yeniden örneklemede bir isteğin bütün tekrarları ve iki motoru
birlikte kalır. Ortalama sıcak ms/token'da en az %10 kazanç ve oran
için tek yönlü %95 üst sınır <1, p95 ve soğuk TTFT için üst sınır
≤1,05; p50 ayrıca. Eksik bellek kanıtıyla sonuç terfi ettirilmez.

`anchor_clock_stats.cluster_ratios` bir hücrede iki motor için aynı
32 istek × 3 tekrarı ister. Nokta tahmininde bütün sıcak aralıkları
birleştirip ortalama, medyan ve p95 alır; soğuk TTFT 96 isteğin
ortalamasıdır. Oran HARP / Q4. Her bootstrap çekilişinde 32 istek
geri koyarak örneklenir (10.000 çekiliş, PCG64 620309); her isteğin
iki motordaki üç tekrarı korunur. Eşitsiz EOS uzunluklarında aynı
token sayısını varsaymaz. Eksik tekrar veya bir isteğin bir kolda
hiç sıcak aralığı yoksa sayısal başarı kararı üretmez. Sayısal rutine
geçerli giriş vermek tek başına sistem kapısını geçirmez.

`verify_anchor_mps.py` **mevcut özel MPS sunucusunu** sorgulayan yerel
Linux ön kontrolüdür; daemon başlatıp kapatmaz, sistem ayarını değiştirmez.
Sunucu limiti aynı tam GPU UUID'siyle ayarlanmış olmalıdır. Kendi
istemci PID'sini ve o cihazın sunucudaki 2.560 MiB sınırını kontrol
etmeden büyük tahsis denemesine geçmez (16 / 2.561 / 16 MiB için CUDA
dönüşleri 0 / 2 / 0). Bu bağımsız probe, iki ölçülen model sürecinin
ayrıca kanıtlanması gereğini ortadan kaldırmaz. WSL negatif kontrolü
geçti; **yerel Linux'ta olumlu deneme henüz yapılmadı**.
Sorgu semantiği: [NVIDIA MPS kontrol arayüzü](https://docs.nvidia.com/deploy/mps/latest/appendix-tools-and-interface-reference.html).

## 32 adımlık geliştirme kontrolü ve tekrar tarifi

Aynı geliştirme isteminde **2 GiB** host sınırında dört yeni süreç:
iki motor × ortak/serbest geçmiş. Dördü de 32 seçimde sona erdi;
EOS nedeniyle kesilen yok. Ortak geçmişte 32/32 seçim iki motor arasında
aynı; serbest üretimde ilk fark yine 4. konumda. Ayrıştıktan sonra
aynı konumdaki tokenların farklı çıkması tek başına kuantizasyon hatası
ölçümü değildir: artık motorların metin geçmişleri de farklıdır.
İki motorun birbirine uyması gerçek metni tam tahmin ettikleri anlamına
da gelmez: ortak geçmişte gerçek sonraki ID'yi **15/32** kez seçtiler.
HARP-Q her iki yolda son çağrıda 47 giriş konumu boyunca 32 bloğun
K/V'sini GPU'da tuttu (12.320.768 B). Host cgroup tepeleri ortak/serbest
HARP-Q için 1.762.201.600 / 1.762.488.320 B. Sıfır swap, cgroup
`max` olayı yok. Q4 mmap sayfalarının başlangıç durumu doğrulanmadığı
için iki motorun süreç zirveleri eş-bellek sistem kıyası değildir.

- Kod: `2224bb5` (ortak token saati, iki motor, denetim),
  `b3190ac` (istatistik ve tavan ön kontrolü). WSL: `$r/anchor-wire.61eSaJ`;
  yerel: `build/anchor-wire-61eSaJ`. Kısa koşular kökte, 32'likler
  `long/` altında. Modeller ve süre günlükleri Git'e eklenmedi.
- Geliştirme girdisi: önceki `anchor-allocate.LRK8uR/panels/cal.npy`,
  dosya SHA-256 `65a0cce941bad73970f0064a783f4d0de787d42fcf3c025faf6a844c8ddbf023`.
  Referans GGUF ve önceki skorlama çalıştırıcısının SHA-256'sı sırasıyla
  `5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32`,
  `b5d784f30c435ab742eaecaa5d4ec0c3771a34b3ed278147bd158f36894eeebf`.
  Yeni clock kontrolü aynı WSL llama.cpp kitaplıklarına bağlı:
  `45884e6b44ef6dba38db58c29b6537843d71af8fe9733bc5600c2182d2da98fc`.
- Eski llama derleme ağacını kullanarak, örneğin
  `g++ -std=c++17 -O2 -I"$tree/include" -I"$tree/ggml/include" scripts/llama_prefix_control.cpp -L"$bin" -lllama -lggml -o wire-control`.
  CUDA backend kütüphaneleri aynı `LD_LIBRARY_PATH` üzerinde olmalı.
  [Önceki cache koşusundaki](ANCHOR_RESIDENCY.md) ayrı scope ve kaynak
  gizleme düzeninde `measure_anchor_wire.py PANEL SHA ROW HORIZON MODE GIB OUT COMMAND ...`.
  Model ve kaynak yolları alt sürecin argümanıdır; üst süreç kaydı
  için boş OUT gerekir. Tanı GPU maskesi fiziksel GPU 0'ın tam UUID'sidir.
- Q4 alt süreci: `wire-control MODEL.gguf 14 16 0 --wire-common`
  veya `--wire-own`; HARP alt süreci: `python -u scripts/anchor_wire_harp.py`
  (girdiler için `--help`). Ardından `oracle_anchor_wire.py`: kısa
  kontrolde her konuma KV'siz tam-geçmiş çağrısı; uzunda `--bulk`
  ile bütün girişler üzerinde KV'siz tek nedensel çağrı ve her konumun
  skorlarının alınması. Q4 her iki kontrolde eski incremental puanlayıcı.
  Son aşama her makinede `audit_anchor_wire.py ROOT CAL_NPY QUALITY_AUDIT`
  (uzun kök için `--long`). Resmî sıra için ayrı
  `freeze_anchor_clock.py CONFIRMATION_PANELS NEW_OUTPUT`; sadece tanı
  koşusu yapmak için resmî paneli açmaya gerek yok.

**Denetim sonucu:** Dört uzun koşudaki 128 argmax, bağımsız puanlayıcıların
128 × 32.000 finite skorundan çıkarılan argmax'larla eşleşti (zamanlanan
ve bağımsız motor arasında tam logit eşliği iddiası değil). İlk dört
adım kısa koşularla da aynı. İki makinede eş SHA-256: kısa denetim
`71f56537a54e82bb918616f15954f11ae79cdef353d5be71c1e0bde788061804`;
uzun denetim `6914442b7aa5926c4e0bf5445b834bcf30b4bc3d8b952d58f0b6a5a0888dfd64`
(WSL `long/audit-verified.json`; ilk boş `long/audit.json` kanıt değildir).
İlk uzun dosya denetimi, kısa testten miras kalan 1 MiB sınırı nedeniyle
4.096.128 B skor dosyasını reddetti. Model tekrar çalıştırılmadı.
Dosya sınırı `4096 + horizon × 32000 × 4`; SHA, dtype, şekil, sonlu
değer ve dosya sonu denetleniyor; 32 satırın kısa teste girmesi reddediliyor.
GPU testi açık WSL paketi: 673/673 geçti. Mac: 672 geçti, GPU testi
gerekçesiyle atlandı; CTest CPU 13 geçti, 20 platform testi atlandı.
