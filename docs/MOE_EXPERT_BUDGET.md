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

## RTX 4090 sonucu: aynı baytta farklı uzman hassasiyeti

Dört kol da (iki bütçe × iki politika) tamamlandı. Dar prefill'de seçilen
0, 2, 7 numaralı uzmanlarda eşit turlu dağılım W6/W4/W4, yönlendirme
ağırlıklı dağılım W4/W8/W2 oldu. İkisinde de uzmanlar için **974.848 B
gerçek hizalı okuma, 732.536 B H2D**; attention'ın ayrıca 147.456 B
hizalı okuması var. Diğer üç konum/bütçe birleşiminde dağılım ve
ağırlık trafiği değişmedi. Dar decode'da yalnız 0 ve 4 seçildi:
417.792 B uzman okuması, 313.944 B uzman H2D. Geniş prefill/decode'da
uzman okumaları 1.671.168 / 557.056 B, H2D 1.255.776 / 418.592 B.

Özgün sentetik BF16 ağırlığın FP32 hesabına göre dört konumun birleşik
hidden göreli L2 hatası dar bütçede **0,20874 → 0,20664** (yaklaşık
%1,00 göreli azalma); geniş bütçede iki kol da **0,20566**. Her kolda
bağımsız kuantize yoğun referansla top-2 aynı, hidden/router/K/V üzerindeki
en büyük mutlak fark 1,79×10⁻⁷; özgün kaynağın sıralı top-2'si ise
yalnız 3/4 konumda korundu. Aktif GPU KV 4.096 B.

Dört kolda toplam **sıfır açılış pack taraması** ve 29.728 B özet tablosu
okuması görüldü. 1, 3, 5 ve 6 numaralı uzmanlar hiç açılmadı. Bu, gerçek
I/O ve native hesap kanıtıdır, **eğitilmiş Mixtral'de dil kalitesi,
gecikme kazanımı veya öngörülü prefetch** kanıtı değil. Küçük L2 farkı
uzman politikasını genel varsayılan yapmaya yetmez.

Ubuntu `expert-budget/audit.json` SHA-256:
`58cc7857c459564b0e75ce79162f689a76a7912069fa570b4b27601cb5a2068d`.
Kaynak `e4cdfed`, aynı deney kopyasında 427 Python testi geçti.

## Tek pakette kaynak → sabit prefix → bütçe denetimi

Ubuntu'da kaynak `4a1c18a`; `/home/ilkergalipatak/harpq-expert-source.xj8Q1m/control`.
Yeni giriş noktası internet kullanmaz ve yalnız yeni bir dizine yazar:

```sh
bash scripts/expert_budget_block.sh fixture "$METADATA" "$FIRST_SHARD" "$TRACE_LIB" "$DEMAND_LIB" "$NEW_OUT"
```

Sabit dört prefix, özgün ağırlık, bağımsız yoğun hesap ve seçili/tüm uzman
I/O izi geçince **aynı** özel pakete doğrulama tabloları eklenir. İki
politika iki bütçede ayrı süreçlerde sınanır. Son denetim sabit-prefix
karşılaştırmasını yeniden hesaplar; başka paketten veya deneyden gelen
özgün rapor kabul edilmez. `pretrained` modu resmî sabit revizyonun ilk
shard, indeks, config ve geometri denetimlerinden geçmelidir; tüm Mixtral'ı
veya sonraki 31 bloğu çalıştırdığı anlamına gelmez.

Bu yeni komut **fixture** ile RTX 4090'da sınandı. Önceki dar/geniş
trafik ve hidden-hata değerleri tekrarlandı. Açılışta 0 pack baytı,
29.728 B doğrulama tablosu; 1, 3, 5 ve 6 numaralı uzmanlar açılmadı.
Bağımsız sabit-prefix denetimi `1c988c9a56bd0c9cd3171fade98a84a1ddc00cb7456ed33f78900c81633816ff`,
trafik denetimi `fbd2e16a103361b85415f216dcda128dfc5661185fca8f698d9b22d65644de2f`,
bütçe denetimi `908446b5e538fe6733cd2565affc3245a55ad3eaa36ea6952632b9ac4a7308cd`.
