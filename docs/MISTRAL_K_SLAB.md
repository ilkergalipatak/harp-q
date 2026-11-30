# Mistral ilk token: yalnız istenen çerçevede okuma ile SHA örtüşmesi

Ölçüm öncesi karar: her host bütçesi (2/4 GiB) ayrı. Çerçeve başına
tek doğrudan okuma ve paralel gövde/çerçeve SHA güncel kontrol.
İki aday aynı dosyayı aynı mevcut hizalı tam-çerçeve çalışma alanının
ayrı **2 MiB** dilimlerine okur. İki SHA bağlamında sıra korunur.
Beklemeli kontrolde önceki iki hash biter, sonra sıradaki dilim okunur;
örtüşmelide bir sonraki ayrık dilim okunurken önceki dilim hash edilir.
Başka çerçeve/model parçası önden getirilmez. Yeni kalıcı ağırlık yok.
CRC32C, kimlik, üst aşama bağı, sıfır dolgu, manifest SHA, sıcak tekrar
kanıtları ve doğrulamadan önce modelin baytlara erişememesi değişmez.

GPU 0, sabit Mistral-7B-v0.1 HQKA0001 tam K öneği, batch 1, 16 giriş
sekiz seçim; satır 1 kendi, satır 3 ortak geçmiş; iki ters sıra, her
süreçte soğuk guest model sayfaları ve sıfır swap. Toplam 24 yeni
süreç. Ana kıyas örtüşmeli / tek-okuma kontrolü: dört ilk-token çiftinin
hepsi hızlı, ortalamada ≥%10 TTFT düşüşü, sıcak ortalama/p95 oranı
≤1,05, tüm süreç zirveleri bütçe içinde. Beklemeli / örtüşmeli yalnız
mekanizma kontrolü. OOM/eksik eşleşme için zaman atama yok. Sekiz
tam skor satırı, tokenlar, KV, GPU tahsisleri, yerleşim, dosya/H2D
baytları ve ilk/sıcak doğrulama muhasebesi sabit referansla aynı olmalı.
Beklemelide hash ile bloklayan okuma çağrısının kesişimi sıfır olmalı.
Bu, işletim sistemi çağrısı ile CPU hash aralığının kesişimidir;
SSD'nin içindeki DMA süresi ya da TTFT tasarrufu değildir. Eşiği
geçmeyen okuyucu varsayılan yapılmaz ve dış kontrole terfi etmez.
