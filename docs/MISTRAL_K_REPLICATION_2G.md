# Mistral-7B: 2 GiB'deki sıcak hız farkı başka isteklerde tekrarlanıyor mu?

[İlk karşılaştırmada](MISTRAL_K_COLD.md) 2 GiB'de iki geliştirme metni
ve dört eşleşmede HARP 779,66, llama.cpp 896,54 ms/token idi. Fakat ilk
token 9,49 vs 4,95 s sürdü. Burada yöntem değiştirilmeden panelin
**diğer iki metni** (satır 0 WikiText-2 train, satır 2 Tiny Shakespeare)
alındı. Bunlar [girdi/doğruluk pilotunda](MISTRAL_K_REQUESTS.md) görülmüş,
bu iki motorun açılım sonrası 2 GiB zaman karşılaştırmasında kullanılmamış
metinler. Bunlara kör test korpusu demiyoruz.

Tek fiziksel RTX 4090 GPU 0, WSL2/ext4, Windows 610.88,
PyTorch 2.7.1+cu126, Threadripper PRO 9955WX; batch 1 ve TF32 kapalı.
Her taze istemci için sert 2 GiB toplam host cgroup, sıfır swap; guest
dosya sayfalarının başlangıçta yerleşik olmadığı kontrol edildi. Ek
ısınma yok; 16 girdi, 8 seçim. HARP: HQKA0001 tam önek, sınırlı
demet önden okuma, yalnız istenen projeksiyon için GPU prefill açılımı,
RAM dot iki terimli Q8, fused çıkış başlığı. KV GPU'da; tüm model GPU'ya
yüklenmiyor. Kontrol: sabit b6000, aynı Mistral-7B-v0.1 Q4_K_M,
14/33 GPU offload, sekiz compute işçisi. İki motor için varsayılan
OpenMP bekleme ayarı çalışan çocuk süreçten doğrulandı.

Her metinde hem kendi greedy geçmişi hem kaynak metniyle ortak geçmiş.
Kollardaki çalışma sırası ikinci tekrarda ters. 16 ayrı süreç, 8 çift,
kol başına 56 sıcak aralık. Birincil sıcak karar: toplam ortalamada
en az %10 kazanım, sekiz istek çiftinin her birinde daha hızlı, host
sınırları ve doğruluk geçerli. Genel süre kararı ayrıca hem p95 hem
TTFT oranı ≤1,05 ister. Tekrarlar ve iki geçmiş yeni bağımsız metin
değildir. Yayın ölçütü için yeni iki korpus ve toplam GPU istemci
sınırı yine gerekli.

## Sonuç

**Sıcak kazanç tekrarlandı; sekiz tokenlık isteğin tamamı hızlanmadı.**

| Tüketicide ölçülen süre | HARP | llama.cpp Q4_K_M |
|---|---:|---:|
| İlk token | 9,458 s | 5,014 s |
| Sıcak ortalama / p50 / p95 | 764,77 / 756,62 / 810,65 ms | 891,55 / 901,30 / 981,81 ms |
| Süreç başlangıcından sekizinci tokena | 14,811 s | 11,255 s |
| Ortalama sıcak guest süreç okuması | 1.916.223.488 B/token | 2.442.504.850 B/token |

Sekiz çiftte kazanç aralığı %12,82–17,06. Toplu ortalama %14,22 daha
hızlı, p95 de daha düşük. Satır 0 ortak / kendi geçmişinde HARP vs
kontrol sıcak ortalamaları 769,22 vs 888,53 ve 759,27 vs 894,84 ms;
satır 2'de 767,09 vs 902,40 ve 763,48 vs 880,42 ms. Bu, önceki
iki istekteki %13,04 kazancın aynı donanımdaki tekrarıdır; yeni
donanım veya yayın için gerekli örneklem değildir.

Soğuk TTFT farkı yaklaşık 4,44 s; yedi sıcak aralık bunun tamamını
geri kazanmadı. **Son token %31,60 daha geç** geldi. Tüketicide READY
zamanları 3,16 vs 3,23 s; READY'den ilk tokena HARP **6,30 s**,
llama.cpp **1,79 s**. Her motorun READY noktası kendi kurulumunun sonu,
aynı miktarda model işinin yapıldığı anlamına gelmez. Bu ayrım,
yalnız Python başlatmayı hızlandırmanın yeterli olmayacağını gösterir.

HARP'ta her sıcak adımda gerçekten 1.916.223.488 hizalı model dosya
baytı istendi ve 2.310.537.216 ağırlık baytı GPU'ya aktarıldı. Demek
ki yalnız dosyadan değil RAM'den de besleniyor. Prefill faturası
4.187.357.184 / 4.185.391.104 B (dosya/H2D). Sıcak süreç okumasındaki
fark %21,55; guest sayaçlarını fiziksel NAND olarak yorumlamıyoruz.
İki motor da sekiz istekte kendi dondurulmuş çıktısını verdi; HARP'ın
tam skorları aynı girdiyle eski yalnız-GPU referansına karşı
`.002 + .002*abs(ref)` toleransını geçti (en büyük mutlak fark
0,000317'den küçük), tekrarları bit bit aynı. Her iki kolda host tepe
2.147.483.648 B; 16 normal bitiş, OOM yok. Yeni dil kalitesi iddiası yok.

**Karar:** 2 GiB sıcak yolunu sabit tut. Yeni shard almadan bu aynı
yolu 48 seçimde ölçmek en faydalı devam: ilk tokenı, 8/16/32/48.
tokenın gerçek varışını ve olası başa baş konumunu doğrudan kaydet.
Kendi geçmişinde erken EOS'u gerçek son olarak sakla, ortak geçmişi
ayrı raporla; sekiz aralığı doğrusal uzatıp uzun istek kazancı
ilan etme. Soğuk prefill ve [4 GiB'deki RAM maliyeti](MISTRAL_K_ISLAND.md)
ayrı, henüz çözülmemiş sorunlar.

## Tekrar denetleme

WSL `$r/krep2.X6fmsK`, `wire-src/` ve `wire/`; Mac kopyası
`build/krep2-X6fmsK`. Çalıştırıcı `launch_k_wire.py --rep2 <kexpand>
--head-fixture <ktransfer> --host <host.so> --expand-lib <expand.so>`.

```sh
PYTHONPATH=src:scripts python scripts/audit_k_rep2.py build/krep2-X6fmsK \
  build/kexpand-8uVLIW build/krequests-qsSTeu build/ktransfer-RIqH5J \
  build/kanchor-Zb7skB/packs/manifest.json
```

Mac ve WSL denetim SHA-256:
`5a89627edc834e7883e29ec124fb416dce8a894ebe26d419f8f89f21a3a8ca45`.
WSL: 792/792 Python testi; Mac: 771 geçti, 21 açık platform atlaması;
CTest 13 geçti ve 20 platform atlaması. Ham skor ve model Git dışında.
