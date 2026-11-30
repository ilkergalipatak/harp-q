# Mistral: equal-byte contiguous up refinement

Calibration protocol (fixed before fitting). Keep W8 down at layers 1, 24, 29,
30 and all non-up weights unchanged. In every system allocate 15,104 optional
up pages of 4096 bytes per target before cache, except for the all-W4 probe
control. Same permutation and earlier fixed train-only page ranking.

1. On the previously sealed 32-window WikiText-train Qswap fit panel, measure
   the paired full-model change in mean NLL for each single full W6 up layer
   against all-up-W4. Four replica lanes in each batch; stable layer-ID ties.
2. Primary focus: best four layers receive full W6, fifth gets one 768-page
   range starting at a 256-page boundary. Secondary spread: one 256-page band
   in every layer, plus a second one in the best 27. Choose the most energetic
   allowed range(s) using only the current token's squared W4 SiLU gate. Ties
   select the lowest offset. Static controls use the same layers, counts and
   bands but sum linearly decreasing weights over the frozen 924-page ranking.
3. Score each pair and dynamic/static 472 controls on 64 *new* WikiText-train
   windows × 64 targets, seed 620401, blocked against eleven previous panel
   seals, the earlier request panel and the initial 511 anchor strata.
   No official test panel is used to fit, screen, or break ties.
4. Internal screening only: upper one-sided paired block-bootstrap 95% bound
   on NLL difference vs dynamic472 must be at most log(1.005), AND mean NLL
   must beat its own matched static arm. Report primary and secondary
   separately. No change to external gates. At most 5 / 59 logical contiguous
   ranges per token respectively; this quality witness is NOT a measurement
   of device bytes, latency, actual read requests or published superiority.

### First screen result and separate follow-up

All six arms completed on GPU 0. The primary focus and secondary spread both
failed the predeclared 0.5% upper bound (respectively +0.784% and +0.767%
on the PPL ratio); neither advances. Mean NLL was 3.042660 for dynamic472,
3.044535 for static472, 3.048098 for focus, 3.048295 for static focus,
3.047505 for spread and 3.057759 for static spread. At training, the four
full up refinements were 30, 29, 28, 13, the partial one layer 24.

New hypothesis, registered after those outcomes and before scoring it: keep
exactly 472 pages in **each** layer and coarsen selection only to 59 aligned
eight-page bands (32 KiB each). Select 59 of 448 bands by the current gate's
squared energy; tie by physical offset. No fitted layer sensitivities for this
candidate. Compare to dynamic472 and the equal-size static eight-page bands
(same frozen page-rank vote rule). Fresh WikiText-train dev panel, seed 620402,
explicitly excluding the preceding 64 windows in addition to historical panels.
Same two-part screening rule, no new test data, at most 1,888 logical up
ranges. If it passes, verify physical demand reads and dense-reference
correctness before making any speed or cross-model claim.

Physical pilot rule (frozen before its clocks): compare old single-page
QD64 vs eight-page selection with the same QD64 reader, unchanged group
pack, 4 GiB no-swap host, identical GPU pool, input row streaming, host down,
8 CPU threads, single GPU 0, batch 1. Two fixed 12-position clock requests
from the historical WikiText/Shakespeare archive, four cold/warmup positions
excluded from warm metrics, both process/panel orders. Require identical
results across repeats, independent dense-oracle top-1 and selected sets
at each position/layer, full FP32 logits within previous 0.003 absolute and
1e-4 relative-L2 tolerances. Require exact 59 MiB optional up reads and H2D.
For a clock win require >=10% lower mean AND p95 on each panel vs matched
QD64. Prior 448 MiB look-ahead and external Q4 clocks remain separate
comparators; the equal-byte pilot is not a new external matched victory.

The equal-byte clock passed (96 forwards; both texts and metrics). Before the
second clock, freeze a different opponent: the established single-layer-ahead
scan, same slots and process orders. Eight-page QD64 must still win both
warm mean and p95 by >=10% on both panels to displace scan on latency. Report
the direct-file volume separately regardless of that decision.

## Sonuç — tek RTX 4090, Mistral-7B-v0.1

İki doğrulanmış shard ve mevcut paketler kullanıldı; yeni veri veya model
indirilmedi. GPU 0 / SM89, sürücü 610.88, PyTorch 2.7.1+cu126, Threadripper
PRO 9955WX, WSL2 6.6.87.2 / ext4. Kalite işlemi aynı anda yalnız bir
projeksiyonu açan yoğun tanıktır; bu işlemin disk trafiği ve süresi
aşağıdaki fiziksel decode sonuçları **değildir**.

Sekizli adayın ayrı geliştirme paneli: 64 × 64 sonraki-token hedefi.
Perplexity: dinamik472 **18,1529**, dinamik sekizli **18,1371**, eğitime
göre sabit sekizli **18,3701**, dış llama.cpp Q4_K_M **18,0490**.
Dinamik sekizli / dinamik472 PPL oranının tek taraflı %95 üst sınırı
**+%0,114**, iç %0,5 sınırının altında. Bu üstünlük kanıtı değil.
Statik sekizliye göre ΔNLL −0,01277 (üst sınır −0,00747). Dış skoru
seçimden sonra aynı panelde tanısal olarak ekledik; Q4_K_M'ye göre ortalama
PPL **+%0,488**, üst sınır **+%1,320**: dış %1 kalite kapısı **geçilmedi**.
llama.cpp 33/33 katman GPU'da, yalnız kalite kontrolü; eşit VRAM hız testi değil.
İki parçada yazılan ham FP32 logitlerinden kayıp WSL'de tekrar çıkarıldı.

Aşağıdaki dört satır **iki ayrı**, sırası terslenmiş A/B karşılaştırmasıdır.
Her kolda her metin için aynı önceden belirlenmiş kimliklerle 2 × 12 tek-token
decode (teacher forcing; serbest üretim değil), gerçek GPU KV, ilk dört
konum ısınma, kalan 16 sıcak gözlem. Ortalamalar ve p95 ms/token; p95
küçük örnekte betimseldir. Her A/B'de 96 tam-model forward, toplam 192.

| Eşlenmiş çalışma ve metin | Sıcak ortalama: kontrol → sekizli | Sıcak p95: kontrol → sekizli |
|---|---:|---:|
| Aynı 59 MiB, tek-sayfa QD64 / WikiText | 377,31 → 214,95 | 432,29 → 287,35 |
| Aynı 59 MiB, tek-sayfa QD64 / Shakespeare | 341,82 → 215,81 | 405,28 → 289,71 |
| 448 MiB önden tarama / WikiText | 201,89 → 203,81 | 218,95 → 217,18 |
| 448 MiB önden tarama / Shakespeare | 198,58 → 203,45 | 206,21 → 208,15 |

Eski seyrek kontrol ile sekizli ikisi de her tokenda 61.865.984 bayt
(59 MiB) ek up kalıntısı okudu ve aynı miktarı GPU'ya aktardı.
Eşit-bayt saatinde sıcak doğrudan okuma istekleri ortalama WikiText'te
11.042,5 → 1.160, Shakespeare'de 11.770,6 → 1.271,1. 448 MiB tarama
kontrolü 32 büyük okuma yapıp yalnız 59 MiB gönderdi. Dolayısıyla
sekizli politika, taramadan **%86,83 daha az ek up dosya baytı** kullanıyor;
bu toplam model baytı veya fiziksel NAND sayacı değil. Önden taramaya
karşı önceden konan %10 gecikme kapısı iki metinde de geçilmedi.
Soğuk ilk konum bu koşulda yaklaşık 8,6–8,8 s. 4 GiB host / sıfır swap,
2 GiB kalıcı host havuzu, 3264 MiB GPU allocator tavanı; gözlenen en yüksek
PyTorch rezervasyonu her iki yerleşimde 3168 MiB. Bu süreç GPU toplamı değil.

Sekizli dosya yolunda bütün 24 greedy tahmin ve 768 katman/konum sayfa
**kümesi** bağımsız yoğun referansla aynı. WikiText'te bir kümenin sıra
farkı var. En yüksek mutlak logit farkı 0,000247; iki tekrar arşivi aynı.
Ham veriyi ve paketleri Git'e koymadık. Karar: sekizli yolu **az-okumalı
aday olarak sakla**; önden taramanın veya dış karşılaştırıcının yerine
genel hız varsayılanı yapma. Bu aşamada başka model ailesine aktarılmış
bir üstünlük iddiası yok.

### Yeniden denetim ve sonraki karar

WSL çalışma kökü `qlayer.cxf0UF`, Mac aynası `build/qlayer-cxf0UF`.
Üretim sırası: `freeze_qlayer.py`, `launch_qlayer.py probe/screen`,
ayrı pencereler için `freeze_qlayer.py --after-first`, `launch_qlayer.py micro`,
`launch_qcompact.py band-oracle/band-clock/band-scan`, ardından tanısal
`launch_qlayer.py external`. Sabit SHA girişleriyle `audit_qlayer.py`
(ilk ekran, `--micro`, `--external`; WSL'de ayrıca `--raw`) ve
`audit_qlayer_clock.py` (eşit bayt, `--scan`) çalıştırılır; bağımsız
özetlerin SHA-256 değerleri sırasıyla:

    fffdb3a12cdd10f0e0e9af37814643e105cac21e1c0c07915c7d2896c2534122
    20b16c34b08c9c1aaa4ad9ccc01862870b0f381f6598176e886fd8ec1403a27a
    a2fe5f1d4fcecc322f8dfd820cfc84d156645c63f30d9e8f7885e83e0faa583b
    717cd8ae3c235e306129cc99c0e7647438f59b730d0b6ed16e69815bee25912a
    42220bf875991089943eb6de08952e0cf0c39cf3b951c0eeb30ff30c15d47d88

Sonraki soru *yine aynı 64 pencerede* farklı bandın daha iyi olup olmadığı
değil. Politikayı (sekizli, 472 sayfa/katman) sabitle; daha önce hiç
puanlanmamış **512 WikiText-test penceresi** için konum ve metin
çakışmalarını kontrol edip kimlikleri sonuçlara bakmadan mühürle.
Yaklaşık güç hesabı: geliştirme panelinde çift-pencere ΔNLL standart sapması
0,02923, %1 PPL marjı ile pilot ortalaması arasındaki fark 0,00508.
Tek taraflı %5 / %80 normal yaklaşım yaklaşık 410 pencere verir; 512
planlama tercihidir, garanti değil. Önceki hesabın 1.243 pencere kapasitesi
yalnız konumsal üst sınırdır. Uygun bağımsız pencere yoksa eski kayıtları
teyit gibi kullanma. Dış %1 sınırı ve eşlenmiş iç/statik kontroller
değişmeyecek. Resmî test kimliği bu turda **yeni seçilmedi**; mevcut kısa
saat metinleri yalnız donanım kontrolü içindi.
