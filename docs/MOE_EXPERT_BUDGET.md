# MoE: aynı SSD bütçesini yalnız seçilen uzmanlar arasında paylaştırma

Bu bir blok deneyi; tam model üretimi veya eğitilmiş Mixtral sonucu değildir.
[Önceki deney](MOE_DEMAND_OPEN.md) seçilmeyen uzmanların okunmamasını
denetledi. Buradaki soru, **seçilen** uzmanlara farklı hassasiyet verilip
verilemeyeceğidir. Mistral karşılaştırmasının istemleri kullanılmaz.

## Sonuçlar görülmeden belirlenen koşullar

Mevcut hidden=256, FFN=512, sekiz uzmanlı BF16 sentetik blok, gerçek HF
top-2 yönlendirme, sabit dört girdi, üç konum prefill + bir decode.
Attention sabit W4; GPU KV ve iki uzman oturumluk LRU korunur. Ağırlık
cache'i sıfır. Bir bütçe birimi bir uzmanın w1/w3/w2 matrislerinin birer
2-bit aşamasını v2 yerleşiminde okumak için gereken **hizalı bayttır**.
Bütçeye attention, metadata ve H2D dahil değildir. Attention ve H2D
baytları ile doğrulama tablosu okumaları ayrı raporlanır; tüm metadata
için bayt toplamı çıkarılmaz. En çok sekiz
pozisyonda bir uzmana yönlenen tüm satırlar aynı ağırlık okumasını kullanır.

Bir ileri geçişte `r` konuma göre, dar bütçe `2r+1`, geniş bütçe `4r`
birimdir; tavan **router çıktısı görülmeden** bellidir. Tüm seçili
uzmanların tabanını önce ayır, sığmıyorsa hiçbir uzman projeksiyonu
çalıştırma. Kontrol kolu kalan aşamaları uzman numarası sırasıyla turlar
halinde dağıtır. Deney kolunda her uzman için normalize edilmiş yönlendirme
ağırlıklarını en yakın Q15 tam sayısına yuvarla ve karelerinin toplamını
al. Bu değerin 4, 2, 1 katı, sıradaki üç residual için azalan öncelikleri
verir. Eşit öncelikte küçük uzman numarası kazanır. Bu **varsayılan bir
hata vekilidir**, öğrenilmiş veya doğrulanmış bir kayıp modeli değildir.
İki kol aynı sayıda hizalı bayt harcar; kalan bütçe yeni uzman açmaz.

**Kabul:** gerçek native çağrı adları ve her birinin prefix'i, GPU ağırlık
aktarımları ve SSD baytları paket yerleşimiyle eşleşmeli; her ileri adımda
uzman baytları bütçeyi aşmamalı. Bağımsız yoğun referans aynı
kararları tüm uygun prefix bileşimlerini deneyerek üretmeli ve hidden,
router, top-2, key, value sonuçları mevcut blok toleransında eşleşmeli.
İki kolun aynı router ve KV ile çalıştığı doğrulanmalı. Özgün BF16
kaynakla (FP32 hesap) hidden göreli L2 farkı her iki bütçede **sonucu
ne olursa olsun** raporlanır. Tek sentetik bloktaki fark dil kalitesi,
gecikme veya eğitilmiş uzmanlarda kazanım kanıtı değildir.

## Yönlendirme kaydıyla ön kontrol — yeni GPU sonucu değil

Önceki bağımsız W4 yoğun bloktan doğrulanmış 4×8 router skorlarıyla
aday kararlar aşağıdadır. Bir aşama üç projeksiyon için 139.264 B.
Burada yalnız **planlanan** bayt ve uzman prefix'i var; yeni native okuma
veya kalite ölçümü yoktur. W değeri bit sayısıdır; listedeki sıra uzman
numarasına göredir.

| Konum / bütçe | Seçili uzman | Sıralı kontrol | Yönlendirme ağırlıklı | Planlanan uzman baytı (iki kolda) |
|---|---|---|---|---:|
| 3 / dar | 0, 2, 7 | W6, W4, W4 | W4, W8, W2 | 974.848 |
| 3 / geniş | 0, 2, 7 | W8, W8, W8 | aynı | 1.671.168 |
| 1 / dar | 0, 4 | W4, W2 | aynı | 417.792 |
| 1 / geniş | 0, 4 | W4, W4 | aynı | 557.056 |

Kontrolün `oracle/report.json` SHA-256'sı:
`473cf925fc0d570c46e33cfc5ac3d8319a9bb24ce36fd6254b11fc723e553943`.
Diğer üç durumda dağılım değişmediğinden bunlar kanıtlanacak kazanımlar
değil, sıfır fark beklenen kontrollerdir.

## Ubuntu'da tekrar

Sabitlenmiş çalıştırma kaynağı `e4cdfed`; [Mistral zamanlaması ve kalite
kontrolünden](BLIND_DENSE.md) sonra çalışan bağımsız tanılama, aynı GPU'yu
eşzamanlı kullanmaz. Bir SSH bağlantısı açık kalmak zorunda değildir.
Sadece yeniden üretmek için, GPU boşken ve yeni bir mutlak çıktı diziniyle:

```sh
P=/home/ilkergalipatak/harpq-confirm8.CatXKn/moe-proof/package
O=/home/ilkergalipatak/harpq-moe-control.3hxD6h/integrated-fixture/original
L=/home/ilkergalipatak/harpq-authclock.wDE0M9/helper/native/cuda/libharpq_torch_projection.so
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
bash scripts/expert_budget_fixture.sh "$P" "$O" "$L" YENI_MUTLAK_DIZIN
```

Native akış ile yoğun referans ayrı süreçlerdir. Yalnız router'ın iki ID'si
ve iki skoru karar için CPU'ya gelir. İleri hesapta ara aktivasyonlar
ve KV GPU'da kalır; bitince doğrulama için çıktılar dosyaya alınır.
Dosya izi açılışta senkron pack yüklemesini, indeks ve özet tablosu
erişimlerini ayırır. `audit.json` oluşmadan native parite, gerçekleşen
bayt veya kaynak ağırlığa göre hata hakkında sonuç çıkarılmaz.
