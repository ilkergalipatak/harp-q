# Sonraki sistem kapısı: kullanılmayan ağırlığı açılışta da okumamak

**Durum:** mevcut davranış ve dosya geometrisi doğrulandı; aşağıdaki
isteğe bağlı açılış kipi henüz uygulanmadı veya hızlandırma olarak ölçülmedi.

[İki bellek bütçeli gerçek Mistral deneyi](REPAIRED_ENVELOPES.md)
başlangıç ve decode darboğazlarını ayırıyor. Mevcut v2 okuyucu metadata ve
bağımlılıkları doğruladıktan sonra açılışta her mevcut pack'i 64 KiB'lık
tamponlarla baştan sona SHA-256'dan geçiriyor. Ağırlıklar GPU'ya topluca
yüklenmiyor fakat W4 çalışırken W6/W8 dosyaları da bir kez okunuyor.
2/4 GiB koşularının tamamında HARP-Q süreç sayacı hazır anında yaklaşık
8,67 GB; açılıştan hazır olana kadar 32,07–32,56 s. Bu sayaç ortak
parametreleri ve diğer süreç okumalarını da kapsar; 32 saniyenin tümünü
hash'e atfetmez. Warm decode ayrı bir problem.

Sabit adayın 22.953.784 B indeksindeki kayıtlar bağımsız geri okundu:
dört dolu pack'in her birinde 11.776 sıralı fiziksel extent her baytı
(padding dahil) boşluksuz ve çakışmasız örtüyor; boot boş. Toplam 47.104
tam paketin SHA-256 değerleri için ham tablo **1.507.328 B**; kimlik,
sürüm ve bağlayıcı metadata bu hesapta yok. Bu sayı başka dosya biçimleri
için genel üst sınır değil.

1. Hazırlıkta eski tam pack SHA'larını doğrula. Sürüm numaralı, güvenilen
   paket makbuzuna bağlanan küçük bir digest tablosu çıkar. Her kayıt
   pack kimliği, ofset, fiziksel uzunluk ve tüm padding'i kapsayan içerikle
   eşleşmeli. İndeks ve tablo birbiri yerine kullanılamamalı. Çalıştırma
   dizinindeki doğrulanmamış bir manifest kendi güven kökü olamaz.
2. Mevcut **eager** v2 ve bozuk mevcut dosyayı açılışta reddetme sözleşmesi
   değişmesin. Ayrı opt-in kip, bildirilmiş boyutları, dosya kimliğini,
   indeks SHA'sını, güvenilen tabloyu ve bağımlılıkları açılışta doğrulasın;
   her *gerçekte okunan* fiziksel paketi GPU/cache'e teslim etmeden kontrol
   etsin. Kullanılmayan isteğe bağlı aşamanın içerik doğrulaması ertelenir;
   bu farklı hata zamanlaması açıkça belgelenmeli. Eksik zorunlu dosya
   açılışta reddedilsin; bozuk veri asla hesap, cache veya tokena dönüşmesin.
3. Sahte/takas edilmiş tablo, yanlış ofset, eksik sayfa, değişmiş padding,
   bozuk base/residual, kısa READV, cache yeniden kullanımı ve dosyanın
   sonradan değişmesi için ayrı testler. Kötü niyetli eşzamanlı yazıcıya
   karşı kanıtlanmayan garanti verilmez. SHA'yı sessizce CRC'ye düşürme.
4. Aynı hazır paket, aday ve eager başlatma; pkt ofseti ve istek listesiyle
   W4 açılışında W6/W8 payload'ının hiç okunmadığını göster. İki 2/4 GiB
   zarfında ters sıralı tekrarlar, aynı GPU KV ve aynı logits. Soğuk TTFT,
   yükleme/açılış ve sıcak decode maliyetini ayrı ver. Ancak her iki tekrarda
   TTFT düşer ve talep üzerine doğrulamanın decode maliyeti açıklanırsa
   uçtan uca kazanım olarak değerlendir. Gelişmeden önce rakibe hız/kalite
   üstünlüğü veya Q1 yayın sonucu iddia edilmez.
