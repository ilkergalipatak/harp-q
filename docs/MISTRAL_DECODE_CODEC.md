# Mistral: talep edilen kuantize bitleri açmanın bedeli

## G26 — bir gerçek decode adımının profili

[G23'te](MISTRAL_LIVE_EXTENTS.md) tekil gate/up sistem çağrıları toplam sürenin %0,84'ünden azdı. Kalan süreyi varsayımla GPU'ya veya SSD'ye yüklemiyoruz. Mühürlü G23 tekil okuyucu, aynı prompt ve aynı 4 GiB host/GPU sınırları ile çalışır. Dört prompt konumu normal; yalnız sıfır tabanlı konum 4, yani modelin ürettiği ilk tokenın ilk geri beslenişi, profillenir. Son iki konum yine normaldir. Bu bir performans karşılaştırması veya dil kalitesi örneklemi değildir.

Her sarmalanmış çağrının duvar süresinden iç içe çağrıların **bütün** süresi düşülür; toplam, profillenen adımı verir. İkinci görünüm cProfile'ın ana iş parçacığındaki kendi/cumulative süreleridir; bunlar ilk görünüme eklenmez. CUDA çağrıları bilinçli olarak evreler arasında ayrıca senkronize edilmez: gösterilen, CPU'nun ilgili çağrıda geçirdiği başlatma, hesap veya bekleme süresidir, cihaz üzerindeki kesin kernel süresi değil. Son logit/KV doğrulaması profil adımına dahildir. Token, tüm sayısal tanıklar, ücretli çerçeveler ve H2D gövdeleri G21 ile aynı olmadıkça profil kabul edilmez.

## G27 için ön karar — daha az CPU işi karşılığında daha fazla dosya baytı

**Yalnız** G26'da ebeveyn ve orta paketlerin açılması birlikte adım süresinin en az %40'ı çıkarsa şu pilotu aç: Aynı paketlerin aynı kuantize bitlerini, ikincil entropi kodlaması olmadan HQGT001'in var olan literal modunda sakla. BF16 model yüklemek, açılmış FP32 matrisleri saklamak veya önceden doğru cevabı vermek yok. Yalnız grupla birlikte istenen önekler okunur; her çerçevede boyut, SHA ve önceki çerçeve bağı korunur. Tam sıkıştırılmış kontrol aynı rANS tel biçimindeki [önceden doğrulanmış C++ tablo çözücüsünü](MISTRAL_ONLINE_LOOKUP_REPLAY_PROTOCOL.md) kullanır; daha yavaş skaler G23 karşısında tek başına kazanç yeterli değildir.

Test öncesi sabitler: literal split bankası indeks dahil **1.898.389.504 B** (kodlanmış 1.780.891.648 B); sıcak tam geçiş **2.255.925.248 B** (kodlanmış 2.139.918.336 B). Ortak ağırlık, kota ve H2D aynı; aynı SSD veya tam-model yerleşik bayt iddiası yok. Ek bankayı WSL'de yeni, özel dizine toplam 2 GiB sınırıyla hazırla; ağırlık indirme ve mevcut banka üzerine yazma yok. Builder zamanını inference'a karıştırma.

Sıra **LUT, literal, literal, LUT**; dört ayrı süreç, tek GPU 0, batch 1, dört prompt + üç geri besleme, her zamanki boş başlangıç cache'i. Birinci ve ters sıra çiftlerinin her birinde üç gerçek decode adımının medyanı ≥%20 düşmeli; sıcak dosya cezası ≤%6, gate/up bankası disk cezası ≤%8. Her çıkışın, maskenin ve izin verilen paket sırasının G21 karşılığıyla eşliği zorunlu; gerçek okunan ofset/boyutlar kendi indeksinden yeniden hesaplanmalı. Olumlu sonuç sadece bu iki HARP-Q temsilinin bu istekteki ödünleşmesidir; harici çıkarım motoruna üstünlük veya G11 kalite kararı değildir.
