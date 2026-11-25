# Mistral-7B: ortak, geçiş başına SSD okuma sınırı

Ölçüm öncesi protokol: daha önce doğrulanan, onarılmış Mistral-7B paketi
ve aynı FP32 giriş tablosu/satır indeksi kullanılacak. Yeni model indirilmez.
Amaç, çalışma anında istenen embedding satırlarının **hizalı istek boyunu**
da projeksiyon paketleriyle aynı bütçeye almaktır. Bu bir SSD aygıtı iç
trafiği, KV, model açılışı, süre veya kalite garantisi değildir.

1. Ubuntu/ext4 üzerinde ilk, son iki ve tekrar eden bir satır oku. Kaynak
   dosyaya iki O_DIRECT okuması yapılmalı, sıralı çıktı tamponlu okuyucuya
   eşit olmalı; son sayfa EOF'ta kısa dönse bile bütçeye tam istek yazılmalı.
2. Genel üretim komutu, soğuk paket cache'i, 704/256 MiB GPU/RAM,
   “The sky is”, tek greedy çıktı. W2/W4 seçilebilirken W4'ün soğuk
   projeksiyon maliyeti 3.795.845.120 B; dört ayrı giriş satırı 81.920 B.
   Tam 3.795.927.040 B ile W4, bir bayt eksiğiyle W2 seçilmeli. İki token
   da aynı prompt'un daha önce doğrulanan sabit-prefix ilk tokenına eşit
   olmalı. Yalnız W4'e izin verilirse eksik bütçe tek token yayımlamadan
   ve giriş ağırlığına hiçbir okuma göndermeden reddedilmeli.
3. İki ayrı no-swap host zarfı (2 ve 4 GiB), özel 2.560 MiB MPS sınırı,
   her koşulda ayrı soğuk süreç. Aynı doğrulanmış WikiText satırı 31:
   8+8 prompt, dört greedy çıktı, KV GPU'da. Her zarfta yerleşik giriş
   tablosu/256 MiB GPU paket cache'i ile doğrudan satır/704 MiB GPU cache'i
   karşılaştırılır; RAM cache'i sırasıyla 256 veya 1.280 MiB. İzin verilen
   W4/W6; forward başına 4 GiB birleşik okuma. Her iki yerleşimin **aynı
   prefix dizisini**, aynı dört tokenı ve birebir aynı 19×32.000 FP32 skoru
   vermesi aranır. Sıcak okumalar ve transfer ayrı raporlanır. W4'te önceki
   bağımsız yoğun skorlarla da karşılaştırılır. Tek sıra ve tek tekrar;
   iki bellekte genel kalite–gecikme üstünlüğü testi değildir.
