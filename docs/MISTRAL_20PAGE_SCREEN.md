# Train-only screen: fewer up pages, eight W8 down layers

Fixed before scoring this joint policy. The same SHA-bound single-layer
probes from 32 WikiText training windows rank down layers; take the eight
smallest mean loss deltas, stable layer-ID tie break. No new weights,
test IDs, external baseline comparisons, or throughput claims. The same
2,048 training targets are used to **reject**, not independently confirm.

Evaluate four full-model arms: current dynamic 472 up pages + four down
W8, dynamic 20 + four (diagnostic), dynamic 20 + eight (candidate),
static train-ranked 20 + those eight. All other projections unchanged.
Candidate and original cost precisely 121,110,528 optional framed/logical
bytes/token before any cache; up residual changes from 59 to 2.5 MiB.
The four-layer diagnostic has a smaller budget, not a rival of equal size.
Keep the candidate for a *fresh*, independent trial only if its mean
training NLL is below both the original and static-eight and it improves
strictly more than half the 32 paired windows over the original. Failure
stops this candidate without spending test windows. Even success is
not a demonstration of quality generalization, a latency win, or a model
family promotion.

## Sonuç: adayı bağımsız teste geçirmedik

RTX 4090 GPU 0 üzerinde, deney dosyaları sınırlandırılmış çalıştırıcıya yalnız
eğitime ait panel bağlandı; WikiText-test ve Shakespeare panel dosyaları
bağlanmadı. Sekiz katman **1, 4, 5, 16, 23, 24, 29, 30** (sıfır tabanlı).
Her kolda aynı 32×64 hedef, tam 224 projeksiyon; CPU ve GPU FP64 kayıp
hesabı konum başına doğrulandı. Aşağıda düşük değer daha iyi:

| Eğitim kolu | Ortalama NLL | Perplexity |
|---|---:|---:|
| Mevcut dinamik 472 + dört down W8 | **3,058167** | **21,2885** |
| Dinamik 20 + dört down W8 (daha az bayt) | 3,061872 | 21,3675 |
| Dinamik 20 + sekiz down W8 (eşit bayt) | 3,061323 | 21,3558 |
| Sabit 20 + sekiz down W8 (eşit bayt) | 3,067934 | 21,4974 |

Dört ek down iyileştirmesi, sayfaları azaltmanın kaybını ancak kısmen
geri aldı. Eşit-baytlı adayda ΔNLL **+0,003157**; mevcut politikadan
daha iyi **14/32** pencere. Sabit sekizli kontrolü geçmek yetmedi.
**Karar: aday durduruldu**, test kimliği kullanılmadı, kalite politikası
değişmedi. Kuantize yoğun referansın eğitim puanlamasıdır; bu kolun
SSD baytı, kalite genellemesi veya decode hızı ölçülmedi.

Doğrulama: `scripts/audit_screen20.py ROOT SWAP LANG ANCHOR PIN`
(kökler `build/qscan-vOb9YO`, `build/qswap-BHjozY`, `build/qlang-1JZevn`,
`build/mistral-anchor-XdKuDc`).
Girdi makbuzu `0439675102970b09d5c0719ccb72b9df9d7e408d34526f63064f22013cf2d9d2`;
bağımsız WSL/Mac denetimi `340ad72dd558819f2b7050f4036a0257b53356289c9202499f018d31dd5c3465`.

Sıradaki hipotez bütün katmanları kısıp down'a bütçe aktarmak değil.
Dört W8 down sabitken 32×472 = 15.104 up sayfasını, eğitimde ölçülen
katman hassasiyetine göre daha az ve büyük dosya okumalarına dağıtmak.
Örneğin dört tam katman + beşincide 768 sayfa aynı 59 MiB eder; bu
**aday sınıfı** için aritmetik örnektir, doğrulanmış katman seçimi veya
kalite iddiası değildir. Önce küçük eğitim elemesinde eşit-baytlı
472 politikasına ve sabit yerleşime kıyasla NLL'yi ölç. Ardından ayrı
doğal metinde teyit olmadan model ailesi değiştirme.
