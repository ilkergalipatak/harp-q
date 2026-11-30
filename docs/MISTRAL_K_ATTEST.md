# Mistral ilk erişim: yayıncı tarafından doğrulanmış parça özetleri

Ön kayıt. Soru: önceki 2,53–2,56 s ilk erişim doğrulamasının yeterli
bir kısmını **doğru paketi okumaya devam ederek** kazanabilir miyiz?
Paketler ve manifest değişmez. HQAT0001 isteğe bağlı dış kanıttır;
kimliği güvenilir kurulumdan ayrıca sabitlenir, dosyanın kendi yanında
yazılı özeti tek başına güven kaynağı değildir. Üretici bütün çerçevelerin
dosya/gövde SHA-256, CRC32C, başlık, dolgu ve üst aşamasını doğrulamadan
kanıtı yayınlamaz. Deneyde orijinal paket ve özel ölçüm kopyasından
bağımsız üretilen iki kanıt bayt bayt eşleşmeli.

Tablo özgün manifest ve sıralı decoder envanterine bağlanır. Her kayıtta
doğrulanmış gövde SHA-256'sı ve **hizalı dosyanın tamamının** sıralı
1 MiB parça SHA-256'ları vardır. İlk erişimde dört CPU işçisi yalnız
talep edilen tek çerçevenin parçalarını doğrular. İstemci gerçek gövdeden
CRC'yi, başlık ve bağımlılığı, dolguyu kontrol eder. Tüm işler bitmeden
tampon geri verilmez. Sonraki bir residual yoksa geçerli önceki önek
çalışır; bozuk dosyadan veya geçersiz kanıttan sessiz geçiş yok.
Sıcak tekrar kanıtının semantiği aynı. Dijital imza dağıtımı bu deney değil.

Mekanizma: WSL host CPU, 224 gerçek decoder projeksiyonu/480 çerçeve.
2/4 GiB GPU deneylerinin ilgili saklama yerleşimleri, iki ters sıra,
kontrol ve kanıtlı okuma. Dosya okuması ve dönen gövdelerin bağımsız
SHA karşılaştırması doğrulama saatinin dışında. İstemci kuruluşu ve
tablonun yüklenmesi dahil. İki çiftin de hızlı, ortalama doğrulama ve
kuruluş tasarrufunun ≥%31 ve önceki ölçümlü TTFT'nin ≥%10'u olması,
o bütçede GPU A/B'ye izin verir. Bu CPU mekanizma testi model üretimi
veya bellek tavanlı GPU ölçümü değildir.

GPU iç kapısı (yalnız geçen bütçe): Mistral-7B-v0.1 tam HQKA, GPU 0,
batch 1, 16 giriş, 8 seçim, aynı iki metin/geçmiş ve iki ters sıra.
Dört çiftin hepsi daha hızlı, ortalama TTFT ≥%10 düşük, sıcak ortalama
ve p95 en fazla %5 kötü, tam skor/yerleşim/KV/veri faturası eş,
host zirvesi bütçe içinde ve swap sıfır. Tablo sayfaları da süreçten
önce soğuk olmalı, doğrulaması süreç saatinde. Çevrimdışı kurulum
bedeli ayrıca görünür; sonucu llama.cpp üstünlüğü olarak yorumlama.
