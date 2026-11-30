# Mistral: çift tampon hızlandırıyor, dış motoru yakalamıyor

**Karar:** K-paketleriyle GPU'da hesap yapan yol kendi önceki sürümünden
iki host bütçesinde de daha hızlı. Buna karşın aynı 4 GiB host sınırında,
aynı tokenları kullanıcıya gönderen llama.cpp kontrolünün yaklaşık **6,36
katı** süreyi kullanıyor. SSD okumasını ortadan kaldırmak, ağırlıkları her
token için RAM'den GPU'ya göndermenin maliyetini kaldırmadı. Bu WSL
geliştirme ölçümü; [eşit toplam istemci VRAM'li resmî sistem
kapısı](CROSS_FAMILY_DECISION.md) açılmadı. Başka model indirilmedi.

## RAM hazırlığı ve aktarımı

[Önceki dört istek](MISTRAL_K_REQUESTS.md) çalışmasındaki doğrulanmış
224 projeksiyon, aynı yerleşim ve tam K kodları. Önceki yolda her düzlem
için ayrı host kopyası ve bloklayan GPU yüklemesi vardı. Yeni deneysel
yol sadece sıcak decode sırasında o anda istenen, doğrulanmış projeksiyonun
mevcut önekini tek bir sabitlenmiş tampona yazar. Düzlemleri tek H2D
kopyasıyla taşır ve GPU'da aynı baytlara bakan ayrı görünümler verir.
İki dönüşümlü yuvanın her biri hem hostta hem cihazda 31,5 MiB (2 GiB)
veya 45,9375 MiB (4 GiB). Önceki DMA tamamlanmadıkça CPU tamponun
üzerine yazamaz; önceki tüketici bitmedikçe cihaz yuvası değişemez.
[CUDA akış beklemesinin kapsamı](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.Stream.html)
nedeniyle bunlar iki farklı bağımlılıktır. Ek host ve cihaz kapasitesi
ayrı sayılır. Önek kısaysa eksik aşama üretilmez. Kalıcı slotlar,
başlangıç, dosya doğrulaması, tek demetlik blok-içi disk önden okuması
ve GPU'daki KV hiç değişmedi.

Önce gerçek boyut ve sırayla, fakat **sentetik host baytlarıyla**, disk ve
GEMV olmadan aktarımı ölçtük. Her yöntem için bir ısınma ve dönen sırada
dört tekrar. Her geometride cihazdan geri okunan düzlemler byte-byte kontrol
edildi. Her hücre tek sıcak tokenın tüm aktarım geometrisi için medyan ms.

| Host tavanı; demet / düzlem | Eski pageable | Paketlenmiş, her demette senkronize | İki yuva | Baştan pinned kaynak, yalnız DMA sırası |
|---|---:|---:|---:|---:|
| 2 GiB; 162 / 340 | 293,41 | 282,76 | 225,62 | 106,19 |
| 4 GiB; 183 / 398 | 286,27 | 288,50 | 225,15 | 105,95 |

Son sütunda aynı büyük pinned kaynağın bir görünümü kullanılır. 4 GiB
geometrisinde 26,72 GB/s; iki yuvada hazırlık dahil 12,57 GB/s. Bu
donanımın teorik limiti, fiziksel SSD ölçümü veya model token süresi değil.

## Tam model, aynı doğruluk ve baytlar

Fiziksel RTX 4090 GPU 0, WSL2 Linux 6.6.87.2, ext4, sürücü 610.88,
PyTorch 2.7.1+cu126, sm_89 fused K çekirdeği, batch 1, TF32 kapalı.
Mistral-7B-v0.1, daha önce doğrulanmış iki geliştirme isteği: WikiText
train satır 0 ortak geçmiş, Shakespeare satır 2 serbest geçmiş. Her
süreç yeni: 16 token prefill + 7 sıcak adım; ek ısınma yok. İki işlem
sırasında iki istek, bütçe başına dört eşleştirme ve kol başına 28
sıcak adım. Önceden söylenen eşik: dört çift de iyileşmeli ve toplam
sıcak ortalama en az %10 düşmeli. CUDA olay profilleri ayrı süreçlerde.

| Host | Sıcak ort. eski → aday | p50 | p95 | İlk forward ort. |
|---|---:|---:|---:|---:|
| 2 GiB | 1090 → 933 ms (−%14,36) | 1063 → 918 ms | 1243 → 1006 ms | 8,961 → 8,978 s |
| 4 GiB | 441 → 367 ms (−%16,73) | 409 → 327 ms | 666 → 553 ms | 9,637 → 9,471 s |

İki bütçede de bütün çiftler iyileşti; sadece tek bir iyi tekrarı seçmedik.
Her konumun 32.000 skoru önceki dosyayla bit düzeyinde aynı. Her sıcak
adımda 2 GiB için 1.916.223.488 dosya / 2.839.019.520 H2D baytı, 4 GiB
için 0 dosya / 2.831.155.200 H2D baytı. Doğrudan dosya baytları Linux'un
süreç sayacıyla eşleşti. Host cgroup zirvesi 2 GiB'de 2.031.947.776 →
2.043.174.912 B, 4 GiB'de 3.873.701.888 → 3.987.484.672 B. Süreç ömrü
boyunca PyTorch canlı cihaz tahsis zirvesi her iki kolda aynı
(1.836.547.072 / 1.891.073.024 B). Bu, ek yuvaların ücretsiz olduğu veya
toplam fiziksel istemci VRAM'inin eşitliği anlamına gelmez.

Sıcak CUDA olaylarında 2 / 4 GiB için H2D ortalaması 178,69 / 141,34 ms;
224 GEMV'nin toplamı 35,26 / 25,33 ms; bu iki aralık kümesinin **kesişimi**
10,01 / 10,76 ms. Diğer GPU işlemleri ve CPU hazırlığı kesişimde sayılmaz.
Profilsiz duvar saatiyle toplanmaz.

**Ayrı kontrol, 4 GiB:** Aynı paketleme, iki yuva ve bütün diğer ayarlar
aynı; sadece H2D aynı CUDA hesap akışında veya ayrı akışta. İki istek,
iki ters sıra; 28 sıcak adım/kol ve ayrı bir aynı-akış olay profili.
Ayrı akış için aranan dört çiftte iyileşme ve toplu ≥%5 kazanç yok:
aynı akış **380,54**, ayrı akış **396,38 ms/token**. Ayrı akış iki çifti
kazandı, ikisini kaybetti; toplu %4,16 daha yavaş. Aynı akışta ölçülen
H2D/GEMV kesişimi tam sıfırdı. **Çift tamponlu paket hazırlama ile elde
edilen toplam faydayı, ayrı CUDA akışına mal etmiyoruz.** Negatif kontrol
yeniden üretme için duruyor; üretim varsayılanı değiştirilmedi.

## Aynı kullanıcı saatinde gerçek rakip

4 GiB host cgroup, swap kapalı, batch 1, aynı iki istek ve iki ters sıra;
iki motorda da başlatma ve her tokenda stdout'a gerçek emisyon, aynı üst
süreçte alım saati. Çalıştırılan aday ana kontrolü geçen ayrı-akışlı çift
tampon sürümü; dış kontrol aynı ağırlıklardan llama.cpp b6000 Q4_K_M,
14/33 katman GPU'da, diğer hesap CPU'da. İkisi de sekiz seçimi tamamladı;
her token bağımsız arşivdeki kendi tam-skor referansına uydu. Bu iki
girdide iki motorun seçimleri de aynı. Paket kolu bu teşhis sürümünde skor
ve kaynak kayıtlarını toplamaya devam etti. İlk token zamanı gerçek
süreç başlangıcı, Python başlatma ve istemci kabulü dahil; salt prefill değil.

Özgün kaynaklar yerine kopyalama sırasında SHA-256'sı doğrulanan, yeni ve
tek bağlantılı özel dosyalar kullanıldı. Her istekten önce salt okunur
görünümde yalnız bu dosyalar için `POSIX_FADV_DONTNEED`; ikinci bağımsız
`mincore` taramasında sıfır yerleşik sayfa: paket 551 dosya / 1.066.848
sayfa; GGUF 1 dosya / 1.066.514 sayfa. Windows/SSD denetleyici önbelleği
veya soğuk NAND iddiası yok. Bu adım saatten önce. Veri Git'te değil.

| Kullanıcıya varış, 4 süreç × 7 aralık/kol | Paket | llama.cpp |
|---|---:|---:|
| Sıcak ortalama / p50 / p95 | 357 / 325 / 586 ms | 56 / 57 / 61 ms |
| İlk token ortalaması | 12,88 s | 4,61 s |
| En yüksek host cgroup zirvesi | 4.203.454.464 B | 4.294.967.296 B |

Dört istek-eşleştirmesinde ortalama süre oranı 6,05–6,73. Hiçbirinde
swap, OOM veya kaydedilmiş tavan-üstü zirve yok. Kontrol host tavanına
ulaştı (toplam 91.842 `memory.events.max`); paket kolunda sıfır. Bu iki
isteğin WSL sonucu; cihaz belleği tüm istemci için sınırlandırılmadığından
ne resmî eşit-VRAM hükmü ne tüm donanımlara genelleme yapılabilir. Eski
native Ubuntu bu turda SSH zaman aşımı verdi.

**Araştırma kararı:** Mevcut 2,831 GB/token'ı 56,09 ms'de taşımak tek
başına 50,47 GB/s ister. Ölçülen 26,72 GB/s hazır-kaynak hızını bir
tasarım hesabı olarak kullanırsak, rakibin %10 altı için tüm zaman
aktarıma ayrılsa bile hedef en çok **1,35 GB/token**: yaklaşık 1,48 GB
daha az. Fiziksel imkânsızlık ispatı değil. 4 GiB yerleşiminde hostta
kalan FFN down/gate/up ağırlıkları sırasıyla **1,068 / 0,495 / 0,495 GB**
H2D yapıyor. Sonraki sınama: bu projeksiyonların bir kısmını doğrulanmış
sıkıştırılmış RAM paketleriyle CPU'da çarpmanın hesap süresini ve sadece
girdi/sonuç aktivasyonunu taşımanın bedelini ölç. Aktif KV GPU'da kalmalı;
CPU yeterince hızlı değilse bu fikri de ele. Bu pilotla yeni model ailesine
veya yayın için hız üstünlüğü iddiasına geçilmiyor.

## Kanıt ve yeniden denetim

WSL `$r/ktransfer.RIqH5J`; Mac `build/ktransfer-RIqH5J`. İlk canlı
deneme sıfır token ile durdu: Windows SMI sorgusu kendisine miras kalan
standart girdi borusunun 109 baytını tüketiyordu. Model olmadan tekrarlandı;
SMI'ye `DEVNULL` sonrası 109/109 bayt kaldı. Hatalı süreç `wire-failed-stdin`
altında ayrı saklanır, saatlere dahil değildir. Düzeltilmiş tam seri sekiz
başarılı istemci. `measure_k_transfer.py`, `launch_k_requests.py --transfer`,
`--streams PRIMARY_SHA`, `k_wire_weights.py` ve `launch_k_wire.py --help`
üretim adımlarını gösterir. CPU'da ham veriden tekrar:

```sh
export PYTHONPATH=src:scripts
x=build/ktransfer-RIqH5J
q=build/krequests-qsSTeu
m=build/kanchor-Zb7skB/packs/manifest.json
p=eece9fd2c6efb4c658aae4109eaa3c416baec2d23a5636e6ea744120ab900ccf
f=7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57
python scripts/audit_k_transfer.py "$x" "$q" "$m"
python scripts/audit_k_transfer.py "$x" "$q" "$m" --streams "$p"
python scripts/audit_k_wire.py "$x" "$q" "$m" "$p" "$f"
```

Üçü de WSL/Mac'te bayt bayt aynı: ana SHA yukarıdaki `p`, akış kontrolü
`3bb318d7bf156bab641aef05d416e3bc3b6b7c33c143abdaf4c54203caf82d7c`,
canlı karşılaştırma `27abb2057196a1e8f48af3a554b3d372fef8aebca610ae87df84a4926ba9e035`.
WSL Python 740/740; Mac Python 729 geçti, 11 gerekçeli platform atlaması;
Mac CTest 13 geçti, 20 gerekçeli atlama.
