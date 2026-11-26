# Mixtral yönlendirme kayıtlarında gerçekten görülen erken çıkarmalar

**Analizden ve saatlerden önce sabitlenen kapsam.** [Yayımlanmış girdi ve olay
tabloları](https://github.com/KenSu223/MOE/tree/133e771294f8d4b4a893e8b844da55a76f3ad2e3/results/mixtral_bos_writer_routing):
BF16 Mixtral-8x7B-v0.1, BOS, WikiText-103 test. Bu veriler **prefill** sırasında
toplanmıştır; modelin kendi ürettiği yanıtların decode izi değildir.
[Yakalama](https://github.com/KenSu223/MOE/blob/133e771294f8d4b4a893e8b844da55a76f3ad2e3/scripts/ext11_writer_routing.py)
ve [yayın filtresi](https://github.com/KenSu223/MOE/blob/133e771294f8d4b4a893e8b844da55a76f3ad2e3/scripts/ext11_writer_routing_analyze.py)
aynı commit'ten: tam top-2 kimlikleri ham dizilerde, yayımlanan tabloda
ise yalnız ilan edilmiş katman–uzman listesinin her seçimi var. Son konum
tablosu da aynı filtreyi kullanır. Eksik kimliği uydurma.

1. 1.100 WikiText penceresinin tamamı, her birinde BOS hariç 127 girdi,
   izlenen 11 katman. İstek veya katman sınırını geçme. İki farklı
   uzman izlendiğinde ikisi de bilinir; daha azı izlendiğinde 28 olası
   çiftten yalnız gözlemle uyumlu olanları tut.
2. Ardışık tek-token çalıştırmayı *varsayarsak*, iki oturum ve artan
   uzman sırası için bir yeniden açılış ancak `min(önceki)==max(şimdiki)`
   ise önlenir. Her pencere–katman için eksik kimliklerin bütün mümkün
   tamamlamaları üzerinden en küçük ve büyük toplamı hesapla. Pencere
   içindeki bir konum iki komşusunda da **aynı** çift olmalı. CPU çözümünü
   RTX 4090'da bağımsız 28×28 geçiş matrisiyle her pencere–katmanda doğrula.
   Tanımlanabilen bitişik çiftlerin oranı koşullu tanıdır, nüfus tahmini
   değildir. Yeni basamak için yeterli veri yoksa nokta tahmini verme.
3. Tam gözlenmiş iki ardışık çiftte tam bir ortak uzman bulunan örneklerden,
   pencere/katman/konum leksikografik sırasındaki **ilk fırsat** ve **ilk
   fırsat olmayan** geçişi al. İkisi de var ise sıralı kimlik kümelerini
   HARP-Q native W6 uzman yükleyicisinde tekrarla. Sıra kümeleri gözlenmiştir;
   aktivasyon, gate katsayıları ve 8 FFN yerine mevcut Mistral-7B deney
   paketi/kontrollü gate kullanılır. Bu, eğitilmiş Mixtral'in uçtan uca süresi değil.
4. İki canlı oturum × 256 MiB GPU ağırlık cache'i; RAM ağırlık saklama yok.
   Önce ilk konumu çalıştır, sonra yalnız ikinci konumun tam uzman bloğunu
   host saatiyle ölç: gate, ek senkronizasyon, oturum açma, okumalar, CUDA
   kopyaları, hesap ve son CUDA senkronizasyonu dahil. Derlemeyi ve sonuç
   yazımını saat dışında bırak. Her kol temiz süreç ve soğuk özel dosyalar.
   Her örnekte dört eşlenik tekrar; korumasız/korumalı (AB), BA, BA, AB.
   Çıktılar bit düzeyinde aynı ve bağımsız yoğun hesapla tolerans içinde
   olmalı. Dört eşleşmenin her birinde en az %5 iyileşme yoksa o örnekte
   güvenilir hız kazancı yorumu yapma. İki sınıfı bir “token/s” sayısına
   birleştirme; ağdan yeni ağırlık veya gerçek kullanıcı isteği yok.
