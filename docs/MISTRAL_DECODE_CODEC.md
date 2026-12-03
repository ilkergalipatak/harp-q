# Mistral: talep edilen kuantize bitleri açmanın bedeli

## G26 — bir gerçek decode adımının profili

[G23'te](MISTRAL_LIVE_EXTENTS.md) tekil gate/up sistem çağrıları toplam sürenin %0,84'ünden azdı. Kalan süreyi varsayımla GPU'ya veya SSD'ye yüklemiyoruz. Mühürlü G23 tekil okuyucu, aynı prompt ve aynı 4 GiB host/GPU sınırları ile çalışır. Dört prompt konumu normal; yalnız sıfır tabanlı konum 4, yani modelin ürettiği ilk tokenın ilk geri beslenişi, profillenir. Son iki konum yine normaldir. Bu bir performans karşılaştırması veya dil kalitesi örneklemi değildir.

Her sarmalanmış çağrının duvar süresinden iç içe çağrıların **bütün** süresi düşülür; toplam, profillenen adımı verir. İkinci görünüm cProfile'ın ana iş parçacığındaki kendi/cumulative süreleridir; bunlar ilk görünüme eklenmez. CUDA çağrıları bilinçli olarak evreler arasında ayrıca senkronize edilmez: gösterilen, CPU'nun ilgili çağrıda geçirdiği başlatma, hesap veya bekleme süresidir, cihaz üzerindeki kesin kernel süresi değil. Son logit/KV doğrulaması profil adımına dahildir. Token, tüm sayısal tanıklar, ücretli çerçeveler ve H2D gövdeleri G21 ile aynı olmadıkça profil kabul edilmez.

## G27 için ön karar — daha az CPU işi karşılığında daha fazla dosya baytı

**Yalnız** G26'da ebeveyn ve orta paketlerin açılması birlikte adım süresinin en az %40'ı çıkarsa şu pilotu aç: Aynı paketlerin aynı kuantize bitlerini, ikincil entropi kodlaması olmadan HQGT001'in var olan literal modunda sakla. BF16 model yüklemek, açılmış FP32 matrisleri saklamak veya önceden doğru cevabı vermek yok. Yalnız grupla birlikte istenen önekler okunur; her çerçevede boyut, SHA ve önceki çerçeve bağı korunur. Tam sıkıştırılmış kontrol aynı rANS tel biçimindeki [önceden doğrulanmış C++ tablo çözücüsünü](MISTRAL_ONLINE_LOOKUP_REPLAY_PROTOCOL.md) kullanır; daha yavaş skaler G23 karşısında tek başına kazanç yeterli değildir.

Test öncesi sabitler: literal split bankası indeks dahil **1.898.389.504 B** (kodlanmış 1.780.891.648 B); sıcak tam geçiş **2.255.925.248 B** (kodlanmış 2.139.918.336 B). Ortak ağırlık, kota ve H2D aynı; aynı SSD veya tam-model yerleşik bayt iddiası yok. Ek bankayı WSL'de yeni, özel dizine toplam 2 GiB sınırıyla hazırla; ağırlık indirme ve mevcut banka üzerine yazma yok. Builder zamanını inference'a karıştırma.

Sıra **LUT, literal, literal, LUT**; dört ayrı süreç, tek GPU 0, batch 1, dört prompt + üç geri besleme, her zamanki boş başlangıç cache'i. Birinci ve ters sıra çiftlerinin her birinde üç gerçek decode adımının medyanı ≥%20 düşmeli; sıcak dosya cezası ≤%6, gate/up bankası disk cezası ≤%8. Her çıkışın, maskenin ve izin verilen paket sırasının G21 karşılığıyla eşliği zorunlu; gerçek okunan ofset/boyutlar kendi indeksinden yeniden hesaplanmalı. Olumlu sonuç sadece bu iki HARP-Q temsilinin bu istekteki ödünleşmesidir; harici çıkarım motoruna üstünlük veya G11 kalite kararı değildir.

## G26 sonucu: zaman nerede geçti?

İlk profilde okuma gözlemcisi, önceden bağlanmış geri çağrıyı kaçırdı: paketlerin kendisi okundu fakat bu süre yanlış evreye yazıldı. Bu koşunun evre tablosu reddedildi. Kapsam sayacı düzeltilip test edildikten sonra **tüm istek** yeni süreçte tekrarlandı; birinci koşudan süre taşınmadı. Aşağıdaki sonuç düzeltilmiş koşunun tek profilli adımıdır. Her iki makinedeki denetçi, yedi geçişi G21’in sayısal tanığı ve ödenen çerçeveleriyle karşılaştırıp aynı kabul kaydını üretti ([SHA-256 listesi](evidence/mistral-decode-profile.sha256)).

| Ayrık duvar süresi | Çağrı | Saniye |
|---|---:|---:|
| Taban paketini açma | 448 | 33,200 |
| Orta paketi açma | 357 | 16,363 |
| Gate/up dosya okuma ve host kopyası (indeks dahil) | 890 | 0,561 |
| Diğer bütün evreler (ortak ağırlıklar, cihaz işlemleri, doğrulama vb.) | — | 7,312 |
| **Doğrulanmış adım** | **1** | **57,436** |

İki paketi açmak **%86,29**: önceden koyulan %40 eşiği geçildi. Ayrı işlev profilinde 12.880 `Rans.decode` çağrısının kendi süresi 36,651 s, NumPy `reshape` çağrılarınınki 5,736 s. İlki yabancı işlev çağrılarındaki süreyi de içerir; saf C çekirdeğinin süresi değildir. Bu sayılar tabloya **eklenmez**. Sonuç, G23’te neden sadece sistem çağrılarını azaltmanın yetmediğini açıklıyor; her cihazda disk önemsizdir demiyor.

## G27 sonucu: aynı model hesabı, farklı taşıma biçimi

**Tek istemde iki eşleştirilmiş çift de geçti.** RTX 4090 GPU 0 ve Ryzen Threadripper PRO 9955WX üzerinde, kodlanmış kolda önceden doğrulanmış native C++ tablo çözücüsü kullanıldı. Kontrol G26'daki daha yavaş skaler yol değildir. Yeni kolda aynı düşük bitli gövdeler SSD'de hâlâ kuantize; token kendi aktivasyonlarından isteğe bağlı aşamayı seçiyor. GPU'ya tam model veya BF16 kopya konulmadı.

| Ayrı süreç, çalışma sırası | Üç geri beslemenin ileri geçişi (s) | Medyan (s) | Host cgroup zirvesi (GiB) |
|---|---|---:|---:|
| 1 · kodlanmış, LUT | 43,899 / 43,797 / 43,761 | 43,797 | 1,663 |
| 2 · literal | 4,090 / 4,138 / 4,065 | 4,090 | 1,647 |
| 3 · literal | 3,993 / 4,073 / 4,002 | 4,002 | 1,671 |
| 4 · kodlanmış, LUT | 43,955 / 43,840 / 43,902 | 43,902 | 1,664 |

İki çiftte medyan süre **%90,66 / %90,88** düştü (**10,71× / 10,97×**). Sıcak dosya okuması **%5,4211**, indeks dahil banka **%6,5977** büyüdü; önceden kaydedilen ≥%20 / ≤%6 / ≤%8 eşiklerinin üçü de geçti. Literal bankanın gerçek dosya tahsisi 1.898.401.792 B; dosya uzunlukları toplamı 1.898.389.504 B. Dört prompt + üç geri besleme ve başlangıç dahil **tam istek** dosya trafiği 16.635.711.488 → 17.447.759.872 B. Süreler warm decode ileri geçişinindir; yükleme/paket üretme, kullanıcıya ilk token veya uçtan uca istek süresi değildir.

Her süreçte GPU reserved zirvesi tam **2.015.363.072 B (1,877 GiB)**; bu fiziksel kart kapasitesi veya bütün sürecin sürücü belleği değildir. Dört sürecin ayrı kapsamı, aynı CUDA/Torch, sıcak ortak ücret 597.491.712 B ve gate/up H2D 1.654.718.464 B/geçiş doğrulandı. Her geçişte indeks ile 448/357/84 taban/orta/son çerçeve; her kol kendi geçerli dosya ofsetinde okudu. İki LUT koşusunun her biri 90.160 entropi çözücü çağrısı yaptı, iki literal koşusu sıfır. Her birinde yedi adımın 224.000 logit değeri, 448 K/V tensör görüntüsü, katman girdi ve ürünleri, karar maskeleri ve dört çıktı ID'si (272, 3607, 354, 272) G21'in bağımsız yoluyla bit eşit.

Kanıt: `decode-codec.qLlaij` dizinindeki [SHA-256 listesi](evidence/mistral-decode-codec.sha256); G26 listesi `decode-profile.fOAoyZ` kökünden doğrulanır. Mac/WSL ve ilk/güçlendirilmiş denetçinin özeti bayt düzeyinde aynı: `1bbe3af5b43a2a6dcce41fee198f29492c170649ec35b9c1a97b99f9cde9cc2a`. İlave denetçi çalışma kimliği ve sayaçların iç içe sırasını kontrol eder; ölçüm ve eşikler değişmedi. Sonradan tüm üç pack ve indeksin içerik SHA'ları, boyut ve disk tahsisleri WSL'de yeniden doğrulandı. Makbuzların yalnız bellekteki kopyasında ofseti 4.096 B kaydırma, tokenları koruyarak KV'yi değiştirme, H2D'ye 1 B ekleme ve önceki süreç kimliğini yeniden kullanma ayrı ayrı reddedildi.

**Ne kanıtlamıyor?** Bu, tek kısa isteğin pilotudur; p95, interaktif ürün hızı, dış motora veya Colibri'ye üstünlük, genel dil kalitesi ya da başka mimaride aynı hızlanma değildir. Yaklaşık 4 s/token hâlâ yavaştır. Şimdilik literal yol **bu bütçedeki geliştirme deneyleri için** adaydır; genel ürün varsayılanı değişmedi. [G11 kör kalite kapısı](MISTRAL_PROTECTED_RATE_PROTOCOL.md) ayrı: önce belge çakışması doğrulanmalı. Sonra, ancak kalite eşiği geçilirse yeni girdilerle iki bütçede güçlü dış kontrol ve ayrı donanım tekrarı; Marian/Granite'e aktarım kendi kanıtını gerektirir.

## Tekrar ve bağımsız denetim

[G21 ortamı](MISTRAL_PROTECTED_GENERATION.md): WSL2/ext4, tek RTX 4090 GPU 0, sürücü 610.88, CUDA 12.6, PyTorch 2.7.1+cu126, deterministik FP32/TF32 kapalı. G23'ün fiziksel split bankasında ve aynı yerel model ortamında çalışılır. Aşağıdaki ilk iki komut GPU'da; değişkenler mühürlü deney dizinleridir. Her başlatıcı ve yardımcıları kendi **yeni, özel, boş** çıktı dizininde bulunmalıdır. G26 için `profile_decode_step.py`; G27 için `build_literal_transport.py`, `literal_transport.py`, `run_decode_codec.py` ve `replay_online_lookup.py` başlatıcının yanındadır. G27 ayrıca önceki deneyin hash'i doğrulanan `online-lease.5elRAF/rans-pair.so` ve `rans-report.json` dosyalarını kullanır. Yerel önkoşullar yoksa deney durur; indirme yoktur.

```sh
bash "$G26/launch_decode_profile.sh" "$G23" "$G21" "$G19" "$FITDIR"
# G26'nın bağımsız denetimi admit_literal=true döndükten sonra:
bash "$G27/launch_decode_codec.sh" "$G23" "$G21" "$G19" "$FITDIR"
```

Repo kökünden yalnız küçük sonuç dosyalarıyla (GPU veya model gerekmez):

```sh
PYTHONPATH=src python scripts/audit_decode_profile.py "$G26" "$G21"
PYTHONPATH=src python scripts/audit_decode_codec.py "$G27" "$G21" "$BUILDER_SHA256"
```

G26 için dört dosya yeterli: `receipt.sha256`, `profile.json`, `split.json`, `split-trace.json`. G27 için `builder.json`, kendi `banks.json` ve `index.bin` dosyaları, dört koşunun üç JSON'u ve makbuzu gerekir. Her ikisi de G21'in bağımsız `split.json` ve `split-trace.json` tanıklarına bağlanır. Ortak uyumluluk metadatasındaki eski disk planı literal yerleşimin ölçülen boyutu değildir; yeni indeks ve dosya tahsisi ayrı sayılır.

### Ek baytlar nereden geliyor?

G21'deki her talebi her iki indekse eşleyince çıkan ücret aşağıda. Ortak projeksiyonlar, satın alma kotaları ve GPU'ya giden gate/up gövdeleri değişmez. Aşama 1 satırı hem zorunlu hem isteğe bağlı alımları içerir; bütün orta çerçeveler her geçişte yüklenmez.

| Sıcak ileri geçiş | Okuma adedi | Kodlanmış dosya B | Literal dosya B | Fark B |
|---|---:|---:|---:|---:|
| İndeks | 1 | 73.728 | 73.728 | 0 |
| Taban | 448 | 1.066.082.304 | 1.176.240.128 | +110.157.824 |
| Orta | 357 | 393.351.168 | 399.200.256 | +5.849.088 |
| Son | 84 | 82.919.424 | 82.919.424 | 0 |
| Ortak ağırlıklar | ayrı okuyucu | 597.491.712 | 597.491.712 | 0 |
| **Toplam** | | **2.139.918.336** | **2.255.925.248** | **+116.006.912** |

Ek baytların %94,96'sı tabanda. **Henüz denenmeyen seçenek:** yalnız orta gövdeleri literal tutmak bu izlerde tam sıcak dosya ücretine %0,2733 eklerdi. Bu bir indeks hesabıdır, hız ölçümü değildir. Karma bankada ebeveyn değiştiğinde alt çerçevelerin bağı tekrar kurulup doğrulanmalı; dosyalar gelişigüzel birleştirilemez.

### G28 — G11'in ek paket bütçesi gerçekten aynı mı?

**Hayır.** G27’nin kapısı aynı seçimi ve sayısal sonucu koruyarak daha kısa sürede çalışmayı, toplam sıcak dosya ücretinin en fazla %6 büyümesi şartıyla sınadı. [G11’in kalite protokolü](MISTRAL_PROTECTED_RATE_PROTOCOL.md) ise her tokenda tam **229.462.016 B isteğe bağlı paket** öngörür. Aynı 84 + 133 paketi satın almak, bu bedelin aynı kaldığı anlamına gelmez.

| Gate/up dosya ücreti, B/geçiş | Kodlanmış LUT | Literal | Fark |
|---|---:|---:|---:|
| İndeks | 73.728 | 73.728 | 0 |
| Seçimden bağımsız, zorunlu | 1.312.890.880 | 1.426.718.720 | +113.827.840 |
| Seçimle satın alınan | 229.462.016 | 231.641.088 | **+2.179.072 (%0,95)** |

Dört koşunun **28/28 geçişinde** fiziksel izden ve gerçek okuma uzunluklarından kontrol edildi. Çift katmanlarda taban ve orta zorunlu, seçilen son çerçeve ek; tek katmanlarda taban zorunlu, seçilen orta çerçeve ek. Literal yolda 84 son paketin ücreti değişmedi; 133 orta paketin her biri kodlanmış kontrolden 16.384 B daha pahalı. Ortak ağırlıkların bedeli bu tabloda yok; G27 toplam sıcak faturasına yukarıda ayrıca dahil. İndeks veya zorunlu baytları ek bütçeye aktararak fark gizlenemez.

**Karar:** G27’nin hız bulgusu değişmedi. Literal yerleşimi G11'in kodlanmış tarifesiyle eşit gerçek baytlı bir servis kolu gibi kullanma. Kalite ekranında dondurulmuş tarife ve 84/133 aynen kalsın; canlı takipte ek, zorunlu, ortak ve toplam baytları ayrı göster. Yalnız zorunlu gövdelerin literal olduğu karma bir banka ayrı bir aday olabilir; henüz kurulmadı veya zamanlanmadı. Bu denetim yeni model sonucu, dil kalitesi ya da GPU çalışması değildir.

Tekrar: önceki `audit_decode_codec.py` komutunun sonuna `--budget` ekle. Aynı tam sayısal ve adres doğrulamalarından sonra her geçişin isteğe bağlı ücreti raporlanır; özgün G27 özetinin varsayılan çıktısı değişmedi. Mac ve WSL rapor SHA-256'sı: `5feb02a8c7cc8bc713b0088c793007625c7ff9fea756f48cba854f9fc22ef08c` ([kanıt listesi](evidence/mistral-decode-budget.sha256)).

Sonraki adımda bu ayrı aday [G29'da gerçekten kuruldu ve ölçüldü](MISTRAL_PRICED_WIRE.md). G27/G28'in aşağı-yukarı aynı görünen paket sayılarıyla ilgili sonuçları değişmedi.
