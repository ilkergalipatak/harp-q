# Mixtral blok 0: W6 → W4 geçişinden sonraki 56 adım (29 Kasım 2026)

Prefill'den sonra V/O projeksiyonlarını W6'dan W4'e indirmek, sürekli W6'ya göre blok çıkış hatasını artırdı. Ancak **bu ek hatanın 56 adım boyunca büyüdüğüne dair net kanıt yok**: ilk ve son sekiz adım arasındaki artış +0,00216; istek bazında eşlenmiş %95 güven aralığı [−0,00523; +0,00929]. [Ön kayıttaki](MIXTRAL_LONG_DECODE.md) üç pilot eşiği de geçildi; varsayılan politika değişmedi.

## Hata nasıl seyretti?

Sekiz ayrı WikiText test girdisinde altı prefill adımından sonra aynı 56 gerçek token, üç politika için de sırayla verildi. KV geçmişi her istekte GPU'da korundu. Yalnız V/O hassasiyeti değişti; Q/K ve uzmanlar W4 kaldı. Tablodaki sayı her konumda BF16 blok çıktısına göre hesaplanan göreli L2 hatasının ortalamasıdır; doğruluk veya perplexity yüzdesi değildir.

| Decode konumları | Sürekli V/O-W6 | Prefill W6 → decode W4 | Ek hata (karışık − W6) |
|---|---:|---:|---:|
| 1–8 | 0,17434 | 0,20570 | +0,03136 |
| 9–16 | 0,16244 | 0,19491 | +0,03247 |
| 17–24 | 0,17265 | 0,20948 | +0,03683 |
| 25–32 | 0,17085 | 0,20758 | +0,03673 |
| 33–40 | 0,17632 | 0,21097 | +0,03465 |
| 41–48 | 0,16931 | 0,20487 | +0,03556 |
| 49–56 | 0,18066 | 0,21418 | +0,03352 |

| Ön kayıtlı ölçüt | Tahmin | Eşlenmiş %95 aralık | Üst uç için sınır |
|---|---:|---:|---:|
| Son sekizde ek hata: karışık − W6 | +0,03352 | [+0,03054; +0,03633] | ≤0,05 |
| Ek hatanın büyümesi: son sekiz − ilk sekiz | +0,00216 | [−0,00523; +0,00929] | ≤0,02 |
| Son sekizde karışık − sürekli W4 | −0,00177 | [−0,00298; −0,00096] | ≤0,01 |

Yedi dilimin hiçbirinde karışık politika sürekli W6 kadar BF16'ya yakın değildi. Farkın en yüksek olduğu dilim son değil, 17–24'tü. Sekiz isteğin beşinde son dilimde fark ilkinden büyüktü; güven aralığının birimi 448 bağımsız token değil, **sekiz eşlenmiş istek** (10.000 bootstrap tekrarı; tohum 20261129). Küçük bir büyüme dışlanamaz. Son dilimde karışık politika sürekli W4'ten az da olsa daha düşük hata verdi.

## Seçilen uzmanlar ve paket trafiği

448 decode konumunda BF16'nın seçtiğinden farklı bir top-2 uzman **kümesi** sürekli W4 / karışık / sürekli W6 için sırasıyla 76 / 73 / 59 kez seçildi. Yalnız sıranın değiştiği konumlar ayrıca 17 / 16 / 7 idi. Bunlar BF16'dan sapmalardır: paketli yol her kolda kendi yoğun kuantize referansıyla sıralı top-2'de tam eşleşti. İz denetimi gerçek okumaları seçilen uzman ve istenen paket aşamasıyla eşleştirdi.

Decode'da sürekli W6'da 98.576.629.760 bayt, karışık politikada 96.007.618.560 bayt doğrudan paket okuması kaydedildi (%2,61 azalma). Bunlar çalışma zamanının okuma sayaçlarıdır; fiziksel disk bant genişliği veya hızlanma ölçümü değildir.

## Doğrulama ve yeniden inceleme

- Windows/WSL2, fiziksel RTX 4090 GPU 0 (`GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`); tek GPU, ilk resmi shard, Mixtral-8x7B blok 0. PyTorch 2.7.1+cu126. Çalıştırıcı: `d2dc24c9d5f5dd1a70fb00f580956dbdee5b11e1`. 597 taşınabilir test geçti. BF16 ve üç politikanın yoğun/paketli yollarının yedisi de tamamlandı.
- Isınma girdisi doğrulandı, ölçüme katılmadı. Her kolda kuantize referansa karşı hidden/router/K/V toleransı ve paket izi kontrol edildi. Paketli ve yoğun hidden arasındaki en büyük mutlak fark üç kolun tamamında 0,000016'nın altındaydı. Bu sayısal uygulama doğruluğu kontrolü, yukarıdaki BF16 kalite farkından ayrıdır.
- `audit.json` ve aynı koşunun çevrimdışı `replay.json` dosyaları WSL'de ve Mac'e aktarıldıktan sonra bayt düzeyinde aynıydı. İkisinin SHA-256'sı: `13b0c4e4d19eb25e9cf12216ca9f61a9f4441663a97416224f1a60d3a6657e93`. Üç kolun 448'er konumdaki hataları, yedi dilim ve eşlenmiş aralıklar, kaydedilmiş blok çıktılarından ayrı bir FP64 hesapla yeniden doğrulandı. Replay ikinci bir GPU deneyi değildir.
- WSL kanıt dizini: `~/harpq-wsl-preflight.LPsJWC/harpq-wsl-horizon.bLmkkY/`. Mac'teki doğrulanmış küçük raporlar: `build/wsl-horizon-bLmkkY/` (Git dışında). Daha önce yarıda kalan `PupYsG` koşusunun çıktıları bu sonuca karıştırılmadı.

Bu sonuç yalnız sabit token dizileriyle beslenen ilk blok için geçerlidir. Üst katmanlarda hata birikimini, serbest üretim kalitesini, 56 adımın ötesini veya uçtan uca gecikmeyi ölçmez. Bir sonraki araştırma sorusu, aynı farkın birden fazla katmandan geçtikten sonra çıktı logitlerinde büyüyüp büyümediğidir.
