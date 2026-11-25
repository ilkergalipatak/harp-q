# Aynı aşamadaki bitişik SSD okumaları: ölçüm protokolü

Hedef: önbellek isabetlerini, aradaki boşlukları veya henüz gerekmeyen
aşamaları okumadan, aynı ağırlıkları daha az SSD isteğiyle getirmenin
değerini ölçmek. Üretim çalışma yolunu şimdilik değiştirmiyoruz.

Ölçümden önce sabitlenen karşılaştırma: [Mistral-7B uniform](KV_SHIFT.md)
ile aynı 64 konum ve aynı bellek bütçeleri; gerçek başarılı tekli O_DIRECT
SQE gönderimlerini kaydet. Her matrisin istekleri, baytları, isabetleri ve
bütün logitleri izsiz koşuyla eşleşmeli. Her fiziksel konumu v2 indeksine
bağla. Aşama, matris, pack, forward, atlanan chunk veya dosya boşluğunu
geçme. Geometri için 1/2/4 paket, maksimum 1 MiB. Bunlar uygulamanın
istekleri; NVMe denetleyicisinin fiziksel işlem sayısı değil.

İlk sıcak forward (grup 1) için tek ve en fazla dört paketli iki sıralı
fio replay: aynı **dosya, ofset sırası ve bayt kapsamı**, io_uring, direct,
QD1, bekleme taklidi yok. Sıra AB/BA/AB/BA, dört çift; A tek paket. B
en az üç çiftte daha hızlı ve çiftler arası medyan süre düşüşü ≥%10 ise
sınırlı native prototip için gerekçe vardır. Bu yalnız I/O deneyi; CRC,
GPU kopyası, GEMM, token/s veya üretimde hata geri alma sonucu değildir.
