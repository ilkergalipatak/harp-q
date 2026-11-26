# Tam boy uzmanı baştan taramadan gereken hassasiyet paketlerine erişmek

## Sonuçlardan önce sabitlenen deney

İki native kol aynı kaynaktan derlenir. Normal ve istek üzerine açılışta
**tek** 256 KiB kayıtlı slot, aynı stage FD tekrar kullanımı, aynı korumalı
iki uzman, uzman başına 256 MiB GPU cache, RAM ağırlık cache'i sıfır.
Extent birleştirme, seçici base yerleşimi ve önceden yükleme yok. Tek fark:
normal açılış tüm pack'leri SHA-256 ile tarar; diğerinde çevrimdışı
mühürlenmiş tablo dışarıdan verilen özetle bağlanır ve istenen fiziksel
paketin padding dahil SHA-256'sı ve mantıksal CRC32C'si H2D'den önce
denetlenir. Bu bir bütünlük denetimini atlama seçeneği değildir.

- Mevcut tam boy sekiz **Mistral-7B FFN** paketi; özgün Mixtral ağırlıkları
  değil. Önceki sayısal olarak doğrulanmış tek-token çifti
  `[5,6] → [0,5]`, W6. Üç uzman açılmalı, 5'in ikinci kullanımı GPU'dan
  gelmeli. İki kolda native çıktı, SSD/H2D sayaçları ve tekil doğrudan
  dosya/ofset/uzunluklar eşleşmeli. İki vektör önceki yoğun doğrulamaya
  bağlı native dosya özetleriyle de eşleşmeli.
- Açılışta senkron `pread64` ve hesap sırasında `io_uring/O_DIRECT` okumalarını
  ayrı ölç. Tam taramada her açılan uzmanın *kullanılmayan dördüncü aşaması*
  da okunmalı; talep kipinde açılış pack okuması ve dördüncü aşama doğrudan
  okuması sıfır olmalı. Her kolda yalnız özel dosya sayfaları soğutulur ve
  denetlenir. Bu izli koşudan hız veya NAND trafiği iddiası çıkarma.
- Ayrı özel kopyalarda yanlış tablo pini reddedilsin; base eksikse sonuç
  üretilmesin; ilk residual eksikse W8 sağlam W2'ye dönsün. Son residual'ın
  yalnız fiziksel dolgusunu boz: W6 sağlam kalsın ve W8 sağlam W6'ya
  dönsün. Dosya biçimi ve varsayılan açılış değişmeyecek.

## Ayrı, izsiz zaman deneyi: önceden belirlenen karar

İzli koşu sayısal ve dosya/ofset kapılarını geçtiğinde, iki kolu aynı izsiz
Release kitaplığında karşılaştır. Normal tam taramada OpenSSL hızlı SHA açık
olsun. Her taze süreçte yalnız özel paket dosyalarının sayfalarını soğut;
ısınma yok, batch=1. FP32 aktivasyon ve router girdileri hazırken GPU'yu
senkronize et; router, uzman açma, doğrulama, transfer ve FFN dönüşünden
sonraki GPU senkronizasyonuna kadar duvar süresini ölç. Süre içine Python
başlatma, soğutma veya sonucun diske kopyalanması girmez. Birinci ve ikinci
çağrının süre toplamı birincil ölçüt: dört eşin **her birinde** en az %5
azalma. Normal/talep sırası AB, BA, BA, AB. İkinci girdiyi üçüncü kez değil,
üçüncü çağrı olarak aynen tekrarla: açma, SSD ve ağırlık H2D sıfır ve 1.728
GPU isabeti olmalı. Bu kontrolü birincil toplamın dışında tut. Hız kapısı
geçilmezse genel varsayılanı değiştirme; açılış I/O bulgusunu ayrı kaydet.
