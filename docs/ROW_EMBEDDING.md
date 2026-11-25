# Mistral-7B: bütün girdi tablosu yerine gereken satırlar

**Ölçüm öncesi protokol.** Onarılmış gerçek W4 paketi, değişmeyen 32
katman / 224 projeksiyon ve ayrı 500 MiB FP32 çıktı başlığı. Girdi
tablosunun her satırı 4.096 FP32 (16 KiB). Mevcut safetensors dosyası
değişmez. Kaynağın tüm SHA-256'sı çevrimdışı doğrulanırken satır özetleri
üretilir; çalışma anında ~1 MiB'lık sabitlenmiş indeks okunur, yalnız istenen
satırlar konumundan okunup doğrulanır. Tek forward'da yinelenen ID diskten
bir kez istenir. Sıra ve tekrarlar korunarak pinned RAM'den GPU'ya geçer.
Bu giriş yolu tamponlu `pread` kullanır; projeksiyonların O_DIRECT
sayılarıyla uygulamanın istediği embedding baytlarını birbirine karıştırma.
Aktif hidden, attention ve KV GPU'dadır, yalnız token ID'leri seçime gelir.

Üç ayrı süreç: (A) tablo GPU'da ve GPU/RAM paket önbelleği 256/256 MiB,
(B) istenen satırlar ve aynı önbellek, (C) istenen satırlar ve 704/256 MiB
önbellek. C, serbest bırakılan 500 MiB'ın yalnız 448 MiB'ını kullanır;
tüm modeli saklamaz. RTX 4090 üzerinde her iş için 2 GiB host cgroup,
swap=0, ayrı 2.560 MiB MPS istemcisi, aynı soğuk özel model dosyaları,
ısınma yok. Önceki WikiText satır 31, 16 girdi (8+8), dört greedy çıktı.

19×32.000 logit A/B/C'de aynı olmalı; ayrıca SHA-sabit bağımsız yoğun
W4 skorlarında aynı argmax ve atol=rtol=.002 gerekli. B'nin PyTorch tahsis
zirvesi A'dan en az 490 MiB düşük; C'nin ilkinden sonraki her geçişte
hizalı projeksiyon okuması B'den en az 200 MiB düşük olmalı. Aynı dört
çıktı/aynı hassasiyet, OOM ve fallback yok. Açılış ve forward süreç blok
okumaları, PyTorch tahsisi ve native GPU cache ayrı raporlanır. Tek örnek,
zamanlama veya dil kalitesi üstünlüğü testi değil. Varsayılan yol değişmez.
