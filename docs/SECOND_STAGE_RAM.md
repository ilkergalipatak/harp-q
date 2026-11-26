# Yalnız boş kompakt RAM'de ikinci aşama: canlı deney

[Önceden hesaplanan tahmin](COMPACT_RAM.md#sonraki-deney-boş-kalmış-ayrılmış-ram)
aynı Mistral paketinde 2 GiB süreçte sıfır, 4 GiB'de 1.360 paket ve
345.419.776 B sıcak hizalı SSD okuması. İkinci aşama hiç GPU'da tutulmaz;
H2D'de kazanç beklenmez. Yeni ağırlık, veri veya hassasiyet politikası yok.

Anahtar aynı açık ve değişmez okuyucudaki (chunk, aşama); hangi GPU/RAM
tabanlarının seçildiği değişmez. Ek yer başlangıçta boştur. Sadece ihtiyaç
üzerine okunan, doğrulanan ve bütün matris aşaması biten paket yerleşiktir.
W2 sorgusu ek paketler için kredi alamaz. Cache temizleme her iki aşamayı
boşaltır. Bozuk optional SSD aşaması daha düşük prefix'e döner; bozuk
yerleşik RAM veya değiştirilmiş kaynak geçerli paket gibi kullanılmaz.
Normal ve eski native açılışlar aynı kalır; yeni seçenek isteğe bağlıdır.

**Ölçümden önce sabitlenen kabul:** [önceki canlı MLP deneyi](MISTRAL_MLP_STREAM.md)
ile aynı tutulan panelin ilk 10 girdi konumu, aynı GPU KV ve 8+1+1 adım.
Sadece `gate4/up6/down8` adayı ile standart W4 kabulünü kullanan yol.
İki düzen (temel ve temel+ikinci), aynı yeni kanonik .so, her RAM tavanında
AB/BA ayrı soğuk süreçler. Orijinal yoğun referansla doğrulanmış eski
native skor dosyasına **bit düzeyinde eşlik**; her matriste aynı prefix,
hassasiyet düşüşü olmamalı. Gerçek GPU H2D ve paket istek sayısı aynı.
2 GiB'de tüm adımlarda I/O aynı; 4 GiB'de ilk adım aynı, sonraki
adımlarda tam 345.419.776 B düşüş. Ayrılmış cache veya host/GPU tavanları
artırılmaz; toplam RSS ayrı raporlanır. Sürelerin karşılaştırması ikincil:
bu giriş dışında genel hızlanma iddiası yok.
