# 2 GiB Mistral: paralel SHA ile soğuk başlangıçtan 48. seçime

Ölçüm öncesi protokol. [İlk uzun çalışmanın](MISTRAL_K_CURVE_48.md) iki
metni (0 ve 2) burada kullanılmaz. Sabit panelin diğer iki metninde (1
ve 3, daha önce sekiz seçimde kullanıldı) her metin için hem kendi
greedy geçmişi hem de ortak geçmiş sınanır. İki ters sıra × iki metin
× iki geçmiş × iki motor = **16 yeni soğuk süreç**. Eski süreçlerden
süre taşınmaz. GPU 0, 2 GiB host cgroup, sıfır swap, batch 1, 16 girdi,
ek ısınma yok. Her başlatmadan önce modelin konuk dosya sayfaları
soğuk doğrulanır. Saat istemci süreç başlangıcından itibaren işler;
sayfaları soğutma işlemi bu sürenin dışında. HQKA0001 tam K paketleri, düzeltilmiş CPU dot, GPU'da
tek projeksiyon açılımı ve **paralel ilk-okuma SHA**; karşısında
aynı checkpoint'in sabit llama.cpp b6000 Q4_K_M, 14/33 GPU offload.

Birincil soru: ortak gözlenen son seçim **48 ise**, tüketicinin 48.
tokenı aldığı gerçek anda hangi motor önde? 8/8 olmadan tam tekrar
demeyeceğiz. İlk ve kalıcı geçişi ayrı raporla; geçiş olmayabilir.
İkincil sıcak kapı: sekiz çiftte de daha hızlı ve toplam ortalamada
en az %10. p95, ilk token, her iki geçmiş, gerçek okuma, bütün host
zirveleri ayrıca raporlanır. Erken EOS, limit aşımı ve süreç hataları
saklanır; doldurma/yeniden koşup yerine koyma yok. Süreç zirvesi
tavanı geçerse eşit ölçülmüş host bellek iddiası yok. WSL toplam VRAM
tavanını kanıtlamaz; bu bir yayın veya model ailesi geçiş kapısı değildir.

Zamanlama sonrası denetim: HARP'ın tüm skorları gerçek beslenen dizide
KV'siz yoğun nedensel referansa (mutlak 0,002 + 0,002 × |ref| ve
aynı seçim); kontrolün seçimleri kendi zamanlama dışı tam skorlarına.
Her iki tekrarda kimlik/sayaçlar ve ilk/tekrar çerçeve sertifikaları
aynı olmalı. Önceden sekiz seçim kaydı olan eşlerde ilk sekiz skor ve
token da eşleşmeli. Yeni koşulda daha erken geçiş görülürse eski
çalışmaya karşı neden-sonuç iddiası yapma: metinler de değişti.

### Ayrı kayıt üstü ön eleme: ağırlıkları birden fazla token için dolaşmak

Dört serbest üretim metni için tek kural, sonuçlara bakmadan sabit: son
iki tokenın geçmişteki en son ayrık eşleşmesini bul; eşleşmeden sonra,
mevcut son iki tokendan önce görülmüş en çok iki ID öner. İlk seçim
normal prefill'den gelir. Her doğrulama turunda ilk uyumsuzluğa kadar
kabul et ve hedefin seçtiği bir düzeltme/ek tokenı ekle. Gelecek prompt
etiketleri, ortak geçmiş, tekrarları bağımsız örnek sayma veya ek model
yok. 48. seçimde dur; erken EOS uzatılmaz. Önceki çalışmanın iki
serbest geçmişi ve bu çalışmanın henüz açılmamış iki serbest geçmişi
ayrı raporlanır. Her metinde ideal sıcak ağırlık dolaşımı en az %10
azalmazsa bu kural için GPU doğrulayıcı geliştirme. Geçse bile süre
veya bayt kazanımı değil; GPU'da nedensel çok-token doğrulama, KV
geri alma ve tüm I/O giderleri ayrıca ölçülmek zorunda.
