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
Bütçe bu blokta yalnız uzman ağırlıklarına uygulanır: attention, metadata
ve H2D dahil değildir; bunlar ayrıca muhasebeleştirilir. En çok sekiz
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
