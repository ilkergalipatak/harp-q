# E6 yerleşimi ortalamayı düşürürken medyanı neden yükseltti?

**Yavaşlayan grup, blok 0'da E3'ü seçip E6'yı seçmeyen decode tokenları.**
E3'ün bir aşamasını yeniden okumak bu gruba tipik olarak yaklaşık 101 ms
ekliyor. E6 seçilen tokenlar daha çok zaman kazanıyor ama iki yerleşimde de
eski genel medyanın üzerinde kalıyorlar. Dolayısıyla ortalamayı ve p95'i
düşürüyorlar; medyanın altına geçen yeni hızlı örnekler oluşturmuyorlar.

Bu, [ilk 768 konum](MIXTRAL_E6_DECODE_CLOCK.md) ve [ayrık 768 konum](MIXTRAL_E6_CLOCK_REPLICATION.md)
için fiziksel GPU 0'daki mevcut zaman kayıtlarının analizi. Yeni shard,
çıkarım, ayar değişikliği veya Mac'te gecikme ölçümü yok.

## Blok 0 uzman seçimine göre eşlenmiş süreler

Hücreler **benzersiz konum sayısı / eşlenmiş gecikme farkının medyanı (ms)**.
Fark her token ve her tekrar için yeni eksi eski; artı işareti yavaşlama.
“Yalnız E3” demek, seçilen iki uzmandan birinin E3, diğerinin E6 dışında
bir uzman olması demek. “Yalnız E6” da benzer şekilde tanımlı. Gruplar ayrık.

| Blok 0 top-2 | İlk: sürekli W6 | İlk: W6→W4 | Yeni: sürekli W6 | Yeni: W6→W4 |
|---|---:|---:|---:|---:|
| Yalnız E3 | 160 / +101,11 | 152 / +100,88 | 129 / +101,48 | 121 / +100,42 |
| Yalnız E6 | 108 / −205,75 | 129 / −204,54 | 145 / −204,89 | 172 / −204,92 |
| E3 ve E6 birlikte | 19 / −101,44 | 19 / −101,88 | 11 / −102,48 | 15 / −104,57 |
| İkisi de yok | 481 / −0,35 | 468 / −0,13 | 483 / +0,02 | 460 / −0,46 |

Native hizalı doğrudan okuma farkı da aynı ayrımı gösteriyor. Dört sütunun
**her birinde**, yalnız E3 grubunda bir konum hariç tümünde +47.841.280 B;
yalnız E6 grubunda bir konum hariç tümünde −95.682.560 B (istisnalarda fark
sıfır). İkisi birlikte seçildiğinde **her konumda** −47.841.280 B; ikisi de
seçilmediğinde **her konumda** 0 → 0 B. Bir tam uzman aşaması 47.841.280 B.
E6'ya yer açılması iki aşamanın yeniden okumasını kaldırıyor, E3'ün küçülmesi
bir aşamanın yeniden okunmasına yol açıyor. Bunlar doğrudan dosya baytları
ve kısmi decode yolunun duvar süreleridir; 101 ms salt SSD servis süresi değildir.

## Genel medyanı ne hareket ettirdi?

Grup medyanlarını toplamak genel medyanı vermez. Bunun yerine her koşulun
eski genel medyanını sabit eşik alıp aynı gözlemin hangi yöne geçtiğini
saydık. Bir konumun iki çalıştırma sırası ayrı gözlem (sütun başına 1.536).
Net yukarı geçiş = aşağıdan yukarı geçen eksi yukarıdan aşağı geçen.

| Genel dağılım | İlk: sürekli W6 | İlk: W6→W4 | Yeni: sürekli W6 | Yeni: W6→W4 |
|---|---:|---:|---:|---:|
| Genel medyan, eski → yeni (ms) | 98,51 → 102,05 | 94,25 → 100,40 | 98,85 → 105,67 | 95,19 → 101,91 |
| Yalnız E3, net yukarı geçiş | +188 | +191 | +161 | +156 |
| E6 içeren iki grup, net geçiş | 0 | 0 | 0 | 0 |
| İkisi de yok, net yukarı geçiş | −62 | −5 | +31 | −60 |
| Tüm örnekler, net yukarı geçiş | **+126** | **+186** | **+192** | **+96** |

Yeni yerleşimde yalnız-E3 ölçümlerinin hiçbiri eski medyanın altında
kalmadı. E6 içeren ölçümlerin de hiçbiri iki yerleşimde o eşiğin altında
değildi. Kontrol olarak sadece yalnız-E3 grubunun sürelerini eski değerine
alıp diğer tüm yeni süreleri yerinde bıraktık. Bu aritmetik karışımda
eskiye göre genel medyan farkı sırasıyla **−0,39; −0,06; +0,21; −0,77 ms**.
Bu, gözlenen artışın hangi gruptan kaynaklandığını sınayan kayıt üstü bir
hesap; aynı VRAM'e ek E3 kapasitesi sığdıran yeni bir yerleşim deneyi değil.

Her karşılaştırmada genel medyan farkı iki çalıştırma sırasında da pozitif.
Keşifsel eşlenmiş %95 pencere-bootstrap aralıkları (yeni−eski, ms): ilk
W6 [1,09; 10,16], ilk W6→W4 [3,11; 14,42], yeni W6 [2,60; 14,39], yeni
W6→W4 [1,36; 14,08]. Panel/yol başına 24 pencere 10.000 kez geri koyarak
örneklendi (NumPy tohum 620296); her pencerenin iki tekrarı, iki yerleşimi
ve 32 decode konumu birlikte taşındı. Aralıklar farklı cihazlara genellenmez.

## Veri ve yeniden hesaplama

1. `scripts/audit_mixtral_e6_clock.py` ile iki panelin dosya özetleri,
   eşlenmiş konumları, sayaçları ve gecikme özetleri yeniden doğrulandı.
   İki çıktı da arşivlenmiş denetimle eşleşti. Mac kopyaları:
   `build/e6-clock-lqHZpI/run1` ve `build/e6-replica-c36EIM/run1`;
   ortak referans `build/e6-budget-bLIgcR/run1`.
2. Her `{tekrar}-{trace33|trace32}-{fixed|swap}.json` dosyasında prefill
   (`pos == 0`) dışlandı. İlk panelin zaman dosyasındaki `route` **blok 1**,
   gruplama için kullanılamaz. Blok 0'ın gerçek `q0` çifti,
   `build/e6-heldout-cn7F3D/run1/{trace33|trace32}.json` dosyasından
   aynı yol, pencere, konum ve token kimliği ile eşlendi. Dosya SHA-256'ları
   bütçe deneyinin işaret ettiği sonuç dosyasından doğrulandı; bütçe koşusu
   zaten canlı blok 0 seçimini her decode konumunda bu kayıtla karşılaştırır.
   Yeni panelde her iki tekrar ve yerleşimde, zaman kaydındaki `q0[0]`
   doğrudan kullanıldı; grup üyelikleri eşleşti.
3. Eski (`x`) ve yeni (`y`) süreler her panel/yol için aynı koordinatlarda
   2×768 dizidir. Bir grup maskesi `g` için ilk tablo
   `median((y-x)[:,g])`; ikinci tablo net geçişi
   `sum(x[:,g] <= median(x)) - sum(y[:,g] <= median(x))` ile verir.
   Yalnız-E3 geri koyma kontrolü `median(where(g_E3_only, x, y)) - median(x)`.

Hassasiyet ifadeleri attention V/O yoluna aittir. E6 her iki yerleşimde W6,
diğer uzmanlar W4. Aynı 1.280 MiB paket bütçesi, batch 1 ve aynı kısmi
Mixtral yolu (blok 0 → blok 1 router) karşılaştırıldı. Tam model üretim
gecikmesi ölçülmedi.
