# Aynı kalite kararında ayrık paketin dosya trafiği ne kadar azalabilir?

**Soru:** [G21'in](MISTRAL_PROTECTED_GENERATION.md) yalnız %0,222'lik kısa-istek farkı yapısal bir tavan mı, yoksa seçilen uzman olmayan yoğun MLP grupları aranabilir bankanın önceden birleştirdiği gruplara çok mu benziyor? Burada gruplar Mistral gate/up kanallarıdır; **uzman veya atlanan decoder katmanı değildir**.

Sadece mevcut fiziksel indeksler, zorunlu ortak projeksiyonların sıcak dosya ücreti ve önceden kaydedilmiş yedi G21 kararı kullanılır. Yeni maske modele verilmez; yeni doğrulama metni, ağırlık gövdesi, CUDA, kalite veya süre ölçümü yoktur. İki okuyucu aynı kararları uygular. G23'teki çağrı birleştirme ek bayt almadığı için bu hesap G23'ün sonucuna bağlı değildir.

Her konumda 224 çift-katman grubundan 84, 224 tek-katman grubundan 133 yükseltme zorunlu. Split bankasında önce zorunlu çerçeveleri, sonra her ailenin birim yükseltme ücretini say. Bu ücret aile içinde tek bir grupta bile farklıysa hesap durur. Aranabilir bankada her grubun tabanı zorunlu; aynı 84+133 grubun tabanında üst uç zaten var. Bunun dışından seçilen her yükseltmede indeksin ilgili ek çerçevesi okunur. Dolayısıyla tam aynı sayıda doğru paketi sığdırmak ile aynı sayıda **bayt** okumak aynı şey değildir.

Her ailede önceden birleştirilmemiş gruplardan tam `m` seçim yapılırsa en az trafik en küçük `m` ek çerçeveyle, en çok trafik en büyük `m` ile oluşur. Diğer seçimleri o ailedeki birleşik gruplardan tamamlamak mümkündür. İki ailenin her uygulanabilir `m` çifti için bu sınırları topla, sonra toplam yer değişimi sayısı başına iki ucu al. Böylece iyimser sınır erişilebilirdir; **bu seçimin kaliteli olduğunu söylemez**. Yüzde paydası ortak projeksiyonlar ve indeks dahil sıcak aranabilir dosya baytıdır. %1 ve %5 burada okunabilirlik için iki trafik işaretidir, yeni bir aday/hedef/kalite eşiği değil.

Gerçek G21 girişleri için karşı kontrol: her split izinden maskeyi yeniden çıkar, iki okuyucunun mühürlü hizalı baytlarına karşı ayrı ayrı doğrula. İlk konum yalnız maske karşılaştırmasında kullanılırken her konumun trafik hesabı **aynı sıcak ortak ücrete** normalize edilir; gerçek ilk istek trafiği olduğu iddia edilmez.

## 448 gerçek gruptan çıkan kesin sınır

| Sabit yerleşim dışından alınan yükseltme / token | Aranabilir sıcak bayt/token (min–maks) | Aynı maskede HARP split'in durumu |
|---|---:|---|
| 0 | 2.138.394.624 | Split **1.523.712 B fazla** okur. |
| 22 | 2.160.111.616–2.162.634.752 | %1 tasarrufun mümkün olduğu ilk sayı; her 22 seçim yeterli değil. |
| 106 | 2.245.554.176–2.253.467.648 | %5'in mümkün olduğu ilk sayı; en iyi durumda %5,039. |
| 175 (mümkün en yüksek) | 2.321.580.032 | Erişilebilir dosya avantajının tavanı **%7,825**; kalite garantisi yok. |

Split her satırda **2.139.918.336 B**; iki kolda aynı **597.491.712 B** ortak ücret dahil. G21'in yedi adımında gerçek yer değiştirme sayıları sırayla **2, 11, 6, 6, 6, 7, 7**: sıcak ortak maliyete göre tek-konum farkı %0,026–%0,461. Tüm istek için G21'de bildirilen %0,222 farklı paydadır. Seçiciyi sırf daha fazla trafik farkı yaratmak için sabit yerleşimin dışına zorlamıyoruz: bunun model hata maliyeti bilinmiyor. Eşit çıktı ve doğru muhasebe gösterildi; her metinde avantaj veya rakip motora karşı hız çıkmaz.

Tekrar: G23 WSL çalışma alanı `protected-rate.ssFVOD/live-extent.t29urB`; [hesap](../scripts/quote_protected_wire_limit.py), [tam sayı zarfı](../src/harpq/protected_wire_limit.py), [başlatıcı](../scripts/launch_protected_wire_limit.sh). Aynı fiziksel banka çalışma dizininde boş bir çıktı alanından başlatıcıya G21 dizinini ver. `wire-limit.json` SHA-256: `1e53d5e2065e6f16040dfca66b47812e1c47027130041be9914ba26e08ed0629`. Yedi kararın iki gerçek faturası da yeniden elde edildi; küçük yapay örnekte bütün maskeler tek tek sayılarak zarfın alt/üst uçları bağımsız sınandı.
