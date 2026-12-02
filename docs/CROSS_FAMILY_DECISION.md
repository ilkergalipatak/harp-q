# Hangi sonuçla bir sonraki model ailesine geçeriz?

**Yoğun Mistral için yalnız kuantizeri değil, hesabın yerini değiştirmek
gerekiyor.** A panelinde 32/32 FFN yerel hatası iyileşirken öğrendiğimiz
düzeltme dil perplexity’sini %12,2 artırdı. Dört katsayılı dil-kaybı
denemesi eğitimde elendi; sadece up ağırlıklarının dönüşümü de V4’ü
geçmedi. Hız açısından ayrı bulgu: mevcut paketler GPU’da hesaplanırsa
ve süreç ayırıcısının 1.728 MiB'inin tamamı ağırlığa verilse bile
PCIe alt sınırı 53,45 ms/token. Önceki iki geniş-bütçe Q4 koşusundan
%10 daha hızlı olma hedefi 51,64–52,34 ms. Bu bir süre ölçümü veya
genel imkânsızlık kanıtı değil; yeni çalışma önce RAM’deki zorunlu
gate ağırlıklarını GPU’ya taşımadan işlemenin bedelini ölçecek.
[Varsayımlar ve denetim](MISTRAL_V4_LINK_FLOOR.md).

**Mistral: ek paketi doğru katmana koymak için yerel hata tek başına
yeterli değil.** İkinci decoder bloğunda (indis 1) iki durumlu kod,
aynı girdide projeksiyon hatasını yaklaşık %67 azalttı; tek başına
uygulandığında dil kaybını iki farklı arka planda da artırdı.
Son sekiz katmandan bu bloğa 32 düzeltme paketi taşımak toplam mantıksal
baytı değiştirmedi, ama perplexity 12,0280 → 12,0321 oldu (Q4_K_M
11,6832). Sadece bu projeksiyonu orijinal BF16 ağırlıkla değiştirmek
de 12,1763 verdi; bu, tam BF16 modelin sonucu değildir. Yeni eşiği
geçmedik. Aynı panelde yeni kota aramadan önce erken katmanların
kuantizasyon hatalarının birbirini telafi edip etmediğini ayıracağız.
[Deney ve kontroller](MISTRAL_DOWN_BUDGET_TRANSFER.md).

**Ağırlık hatası azalırken Mistral dil kaybı artabildi.** [İki durumlu
W2 deneyi](MISTRAL_W2_TRELLIS.md): aynı hız/bellek iddiası olmadan,
aynı paket boyunda 32 katmanın tümünde iki dalın W2 ağırlık hatası
yaklaşık %6,1 azaldı. Fakat kalibrasyon A'da V4 12,028 iken yeni kod
12,096 PPL verdi (Q4_K_M 11,683). Yalnız up 11,920, yalnız down 12,225;
up kazanımı da doğrulama eşiğini geçmedi. [Ayrı seçim deneyi](MISTRAL_REFINEMENT_REGRET.md)
düzeltmeleri önceden görmenin yalnız %0,27 fark yarattığını gösterdi.
Yeni E paneli puanlanmadı. Down dalındaki farkı gerçek aktivasyonlarda
ölçmeden Marian/Granite'e veya yayına geçilmiyor.

**Aynı 422.051.840 ek baytta daha ince paketler Mistral kalite eşiğini
geçmedi.** İki yeni 64 metinlik panelde sınadık. Panel C’de bağımsız
up/down seçimi önceki yoldan ortalama %0,33 daha iyi; panel D’de
32 kanallı paketler kaba seçimden %0,20 daha iyi. İki farkın da
güven üst sınırı sıfırın üzerinde. Panel D’de Q4_K_M farkı **+%6,09**
(üst sınır +%7,83). Seçili paketlerin gerçekten okunduğu ve eksik dalda
temele dönüldüğü doğrulandı; hız kazancı ölçülmedi. Marian/Granite’e
geçmeden önce sabit bütçede daha iyi seçimle kazanılabilecek payı,
2 bitlik temel temsilin hatasından ayıracağız.
[Kaba seçim](MISTRAL_SPLIT_PURCHASE.md) · [İnce paketler](MISTRAL_SUBBAND32.md).

**Mistral'da kaliteyi geniş kapsama yaklaştırıyor; aynı bayta sığdırma
sorunu açık.** [İki yeni panel ve kapsam deneyi](MISTRAL_CONDITIONAL_UP.md):
ilk 64 metinde V4 skalerden %2,68 daha düşük perplexity verdi. Sonraki
64 metinde ortalama fark −%1,09 olsa da güven üst sınırı +%0,57:
bağımsız tekrar eşiği geçilmedi. Q4_K_M 12,398; V4/30 13,313;
112 grubun en derin yolu 12,442 fakat 422 MB yerine 2,055 GB **mantıksal**
ek paket istiyor. Hız ölçülmedi. Ek sözlüğü almıyoruz; aynı bütçede
hangi up/down paketinin daha çok işe yaradığını ayırmadan aile terfisi yok.

**Aynı bayt bütçesinde 2 bitlik temel iyileşti; dil kalitesi kararı değişmedi.**
[Mistral vektör deneyi](MISTRAL_VECTOR_PREFIX.md): 768 kalibrasyon hedefinde
perplexity 14,605 → 14,462. İkinci sekiz metnin yalnız dördü iyileşti;
ikinci yarının ortalama kaybı yükseldi. 32 katmanda yalnız seçilen 960
paketin okunduğunu ve eksik/yanlış dosyada güvenle temele dönüldüğünü ayrıca
doğruladık. Bu ölçüm hız testi değil. [Skaler temel düzeltmesi](MISTRAL_MIDPOINT_BASE.md)
de onay eşiğini geçmedi. Tam Mistral yayın testini açmıyoruz; bu yöntemi
Marian veya Granite'e yaymadan önce 4 bitlik up dalını ayıracağız.

**30 gruplu tam model gerçekten çalışıyor; kalite için denenen ek düzeltmeyi
almıyoruz.** [Canlı üretim](MISTRAL_WIDE_LIVE.md): iki istem, 24/24 token ve
1.728/1.728 sıralı grup seçimi bağımsız kuantize referansla eşleşti. 4/2 GiB'de
sıcak misafir okuması 422,06 MB / 2,175 GB. Paket doğrulama tekrarını azaltmak
4 GiB'de hızlandırdı ama 2 GiB'de %10 hedefini geçmedi.
[Eş-bayt kalite deneyi](MISTRAL_BLOCK_PATCH.md): kalibrasyon yerel hatası
%13,95 azalsa da seçici düzeltme iki panelde mevcut yöntemi güvenilir biçimde
geçmedi (PPL 12,938 / 14,003). Varsayılan değişmedi; Q4 üstünlüğü, yeni aile
ve yayın testine geçiş yok.

**Aynı 422 MB ile 30 grup, 23 gruptan daha iyi; dış eşik hâlâ kapalı.**
[Eşit bayt deneyi](MISTRAL_EQUAL_LEAVES.md): perplexity 12,924 / 14,026;
Q4 kontrolü 11,973 / 13,313. 46 gruba sığ hassasiyet yaymak iki panelde
de geriletti. 30 grupta gerçek kısmi okumalar ve yerel hesap doğrulandı,
henüz bu yolun uçtan uca saati yok. Ayrı [23 gruplu canlı saat](MISTRAL_FUNDED_COST.md)
deneyinde 2 GiB'de yaklaşık %14, 4 GiB'de %7–8 kazanç gözlendi. İki
deneyin sonuçları tek bir kalite–hız noktası olarak raporlanamaz.

**Attention bütçesinin bir bölümünü ihtiyaç duyulan FFN paketlerine
aktarmak iki panelde de işe yaradı.** [W6/23 deneyi](MISTRAL_ATTENTION_FUNDING.md):
4 GiB sıcak okuma 422,05 MB/token; PPL 13,05 / 14,13. Eşleşen Q4_K_M
kontrolü 11,97 / 13,31; üst fark +%10,92 / +%8,20 (hedef +%1).
[Yedi grup ve küçük katsayı tabloları](MISTRAL_SEVEN_GAINS.md) sekiz
grup karşısında güvenilir kazanç sağlamadı. [Tam model canlı W6/23
deneyi](MISTRAL_LIVE_FUNDED.md) de artık geçti: iki metinde 1.216 katman–token
seçimi referansla aynı, dört token bütçeler arasında birebir eşleşti.
4 GiB'de yaklaşık 2,12 sn/token; 2 GiB'de 3,06–3,16 sn/token. Bunlar hız
üstünlüğü değil. Sırada zamanın nerede harcandığını ayırmak ve Q4 kalite
farkını kapatmak var. Yayın verisi ve yeni ailelere terfi kapalı.

**Öğrenilmiş kanal grupları iki panelde de yararlı, dış eşik kapalı.**
[WSL GPU 0 deneyleri](MISTRAL_LEARNED_BANDS.md): sekiz fiziksel pakette
eski HARP-Q’ya göre perplexity geliştirme panelinde %15,46, ayrı
kontrol panelinde %12,82 düştü. Gerçek 4 GiB okuması 429,79 MB/token.
Ancak aynı panellerde Q4_K_M’ye göre üst farklar +%16,53 ve +%13,66;
kabul sınırı +%1. Her iki FFN projeksiyonunu ayrı ayrı iyileştirmek
faydalı, hangisinin önde olduğu panele göre değişiyor. Önce ek baytları
ödenmiş ucuz taban düzeltmesini sınayacağız. Yeni aile, yayın verisi
veya uçtan uca hız üstünlüğü iddiasına terfi yok.

**Yoğun Mistral’da talep üzerine kanal okuma:** [Kalite ve fiziksel
depolama deneyi](MISTRAL_CHANNEL_BANDS.md). Geniş bütçede gerçek okuma
413 MB/token; aynı içeriği bitişik saklamak sekiz ayrı tokenın tamamında
kazandırdı (ortalama −%18,4; dar bütçede −%3,6). Bu dosya okuma süresi,
tam token saati değil. Sekiz grubun seçimini aktivasyona bağlamak sabit
sekizi 64/64 geliştirme penceresinde geçti, ancak PPL 16,10; Q4_K_M
11,97. Dolayısıyla dış kalite–bellek–gecikme kapısı hâlâ geçilmedi.

**Mistral: kalite eşiğine yaklaştık; ortak bellek–hız kapısı kapalı.**
[Aynı bayta dört W4 kalibrasyonu, rol müdahaleleri ve gerçek WSL dosya
okumaları](MISTRAL_W4_ACTIVATION.md): 64 geliştirme penceresinde Q4_K_M
11,9734 PPL; eşit bütçede en iyi yeni W4 12,6974. Yalnız `down_proj`
W8 iken PPL 12,0001 ve dış kontrole göre tek taraflı %95 üst fark
+%0,931. Bunun 960 MiB ek paket maliyetini gate/up'u W2'ye çekerek
ödeyince PPL 16,8733'e çıkıyor. Üstelik 4 GiB'de W8 için yalnız dosya
okuması ortalama 309,82 ms; önceki Q4 tam token süresi 58,16 ms.
Bu sonuç gerçek SSD→RAM→GPU fikrini çürütmüyor: **yoğun Mistral'da
her adımda taşınması zorunlu olan miktarı** azaltmamız gerektiğini
gösteriyor. Korumalı veriler ve koşullu aileler arası terfi kapalı.

**Mistral'da yeni öğrenilmiş taban ve seyrek koruma:** [Deney ve
maliyetler](MISTRAL_W2_FIRST.md). WSL2'de tek RTX 4090'da 2-bit FFN
tabanı 4 GiB RAM sınırında ısınınca ağırlık dosyalarını tekrar okumuyor;
ancak PPL 3969,62. 4 bitte yalnız 32 down projeksiyonunun her birinde
en büyük 256 ağırlığı BF16 saklamak tüm model için 128 KiB ek dosya
ile zayıf varyantı 16965,94'ten 15,35'e, güçlü varyantı 12,98'den
12,79'a getirdi. Q4_K_M aynı panelde 11,97. Kalite ve gecikmede dış
kontrolü birlikte geçtiğimiz anlamına gelmiyor. Bu aşamada bağımsız
yayın verisine veya yeni bir model ailesine geçiş kararı yok.

**Yoğun Mistral, 2 bit FFN tabanı:** [Kalite, gerçek KV ve fiziksel
paket seçimi](MISTRAL_FFN_FLOOR_QUALITY.md). 4 GiB'de ısınmış W2 tabanı
projeksiyon ağırlığı için diske hiç dönmedi. Gerçek aktivasyonlarda 2.048
seçilmiş çerçeve (360,71 MB) sayısal olarak doğrulandı. Ancak 64 geliştirme
penceresinde en iyi uygulanabilir çeyrek seçim PPL 249,4; Q4_K_M 12,0.
Tüm W4 çıktılarını bilen yerel hata seçicisi dahi çeyrek kapsamda 188,8.
Mevcut kodu/seçiciyi yayın adayı saymayın; W2 atamalarını doğrudan
öğrenen yeni tabanın W2 ve tam W4 uçlarını sınayın. Diğer aileler
hakkında bu deneyden sonuç çıkmaz.

**RAM'de hesaplama, yoğun Mistral:** [Sekiz RTX 4090 koşusu ve zorunlu
dosya okumaları](MISTRAL_RAM_PARENT_SPLIT.md). Aynı iki metinde seçilen
paket kümeleri ve birinci sıradaki tokenlar değişmedi. 4 GiB RAM sınırında
kendi GPU yolumuza göre ortalama decode %14,2–15,4 kısaldı; 2 GiB'de
%0,3'ten az değişti. Bu bir Q4_K_M galibiyeti değil. Temel ağırlık
önekleri tek başlarına 4,80 GB/token; mevcut 4 GiB düzeninde diskte
kalan temel dosyaların hepsi ileri besleme bloğuna ait. Aynı yerleşimde
yeniden attention zamanlaması yapmak bu dosyaları ortadan kaldırmaz.

**Yoğun Mistral için dış kontrol:** [Aynı adayla iki RAM sınırında
ölçülen kalite ve decode süresi](MISTRAL_EXTERNAL_HISTORY_CLOCK.md).
Geliştirme istemlerinin birinde Q4_K_M'ye göre PPL +%2,380, öbüründe
−%2,961. Her iki bütçede ve her iki istemde HARP-Q daha yavaş. Geniş
bütçede mevcut 4,047 GB/token H2D yükünün tek yönlü, iyimser hat süresi
126,48 ms; ana dış kontrol 57–58 ms sürüyor. Bu yerleşimde yalnız son
hassasiyet paketlerini kaldırmak aradaki farkı kapatamaz. Bu sonuç
Mistral'ın ölçülen yoğun yoluyla sınırlıdır; seyrek MoE'yi veya farklı
bir hesap yerleşimini reddetmez. Korumalı belgeler kapalı kalıyor.

**Üç ailede güvenilirlik bulgusu (kalite–hız üstünlüğü değil).** İlk
decoder bloğunda iki adım ertelenen artık ağırlığı geri yüklemek,
aynı token girdilerinde bile sonraki skorları her zaman geri getirmiyor.
Bu davranış [yoğun Mistral](MISTRAL_LIVE_DECODE_INTEGRITY.md),
[Granite MoE](GRANITE_LIVE_SUFFIX_GAP.md) ve [klasik encoder–decoder
Marian](MARIAN_LIVE_SUFFIX_GAP.md) üzerinde görüldü. Marian'da bunu
doğrudan önbellek özetleriyle ayırdık: kaynak temsili ve çapraz-dikkat
K/V aynı kaldı; sonraki katmanların öz-dikkat geçmişi değişti. İki
decoder konumunu tekrar hesaplamak Mistral ve Marian'da doğrulandı;
Granite'ta tam replay sonucunu varsaymıyoruz. Son blokta aynı geçmişle
sonraki skorların geri gelmesi, erteleme anında skorların aynı olduğu
anlamına gelmiyor. [Granite zaman profili](GRANITE_TERMINAL_WAIT.md)
bu terminal I/O'nun tek başına anlamlı hızlanma gerekçesi olmadığını
gösterdi. Aynı aday için dış kalite ve iki bütçedeki gecikme şartları
aşağıdaki gibi kalır; bu deneyler o kapıların yerine geçmez.

Bu karar kuralı **gelecek** doğrulama içindir, eski sonuçların başarı
ölçütlerini değiştirmez. Her bütçede testten önce dondurulmuş **tek**
aday ve dış kontrol. Olumsuz deneyi başka eşikle olumluya çevirme.

**Mistral, gerçek kısa istemler:** [64 istemlik fiziksel tekrar](MISTRAL_MC1_DEPLOYMENT32.md)
iki kaynakta da Q4_K_M'ye göre daha düşük ortalama perplexity verdi:
WikiText −%4,075; Shakespeare −%2,448. Ancak +%1 marjına karşı tek
yönlü %95 üst sınırlar sırasıyla −%1,365 ve +%1,562. Birleşik kısa
istem testi geçmedi. Tamamı GPU'da duran Q4 burada yalnız kalite
kontrolü; bütçe eşitliğini veya hız üstünlüğünü göstermiyor.

[Tam ardışık decode paneli](MISTRAL_MC1_DECODE_HISTORY.md) ilk iki
istemdeki olumlu yönü tekrarlamadı. 64 istem, toplam 3.072 eş-geçmişli
decode hedefinde Q4_K_M'ye göre göreli PPL WikiText'te **+%1,545**,
Shakespeare'de **+%0,302**; tek yönlü %95 üst sınırlar **+%3,070**
ve **+%1,974**. İkisi de +%1 koşulunu sağlamadı. KV bütün adımlarda
GPU'da kaldı; her adımda dosyadan 3,475 GB ve hosttan GPU'ya 3,804 GB
ağırlık taşındı. Burada doğrulanan, gerektiğinde yükleme mekanizmasıdır;
genel kalite veya hız üstünlüğü değil. WikiText farkının büyük kısmı
yoğun referansta da var. Sonraki kalite değişikliği geliştirme verisinde
sınanmalı. Daha az bayt okuyan başka bir sürümün kazancı bu modele yazılamaz.

[Yalnız W4 gate ölçeklerinin kalibrasyonu](MISTRAL_GATE_SCALE.md) bu açığı
geliştirme verisinde daralttı: aynı baytla son 48 konumda eski MC1'e göre
PPL −%0,669 (üst −%0,223). Aynı konumlarda Q4_K_M'ye göre ortalama
+%0,813, üst +%1,652. Bu, dış kalite/eşit bellek/gecikme kapısını açmaz;
özellikle bu ölçeklerle W6 ve W8 ağırlık hatası daha yüksektir.

[İki gerçek ardışık geliştirme geçmişinde](MISTRAL_GATE_HISTORY.md) aynı
kalibrasyon 96 eşleşmiş decode hedefinde eski MC1'e göre PPL'yi %1,708
düşürdü; adım başına dosya ve H2D baytları değişmedi. Buna rağmen
Q4_K_M'ye göre PPL %2,663 daha yüksek. Bu sonuç Mistral için başarı
ilanı değil. [Sıradaki 64 belgeli alan aktarımı sınaması](MISTRAL_DOCUMENT_RESERVE.md)
ayrı tutulacak; 67 belgelik rezerv seçim veya ayar için kullanılmayacak.

[64 farklı belgenin ardışık decode sınaması](MISTRAL_DOCUMENT_RESERVE.md#result-q4-tolerance-passes-calibration-superiority-does-not)
tamamlandı: kalibre edilmiş Mistral, Q4_K_M'ye göre PPL −%0,389,
tek yönlü %95 üst sınır +%0,285 ile bu panelde +%1 koşulunu geçti.
Eski MC1'e göre +%0,095 (üst +%0,550): kalibrasyon üstünlüğü
tekrarlanmadı, ortak kapı kapalı. Korumalı 67 belgeyi açmayın.
Ram/VRAM eşitliğinde hız veya modeller arası genelleme iddiası yok.

[Sabit W6 bütçeli tam Mistral geliştirme deneyi](MISTRAL_GATE_TAIL_TABLE.md#result-the-w6-weight-space-improvement-did-not-transfer-to-language-loss)
ağırlık hatası ile dil kalitesini ayırdı. Yeni tablo iki gerçek katmanda
GPU hesabını ve sekiz eksik-paket dönüşünü doğruladı. Ancak 32 kapıda
aynı W6 kademeleriyle son 48 konumun PPL'si orijinal W6'ya göre %0,170,
aynı ölçekli standart W6'ya göre %0,110 daha yüksek çıktı. Birleşik
üstünlük ölçütü geçmedi; bu sürüm genel kalite veya hız adayı olarak
ilerletilmemeli. Klasik Transformer ve MoE'ye bu sonuç aktarılmaz.

[Paket seçimiyle kapı hesabını ayıran yedi koşu ve BF16 kontrolü](MISTRAL_GATE_ROUTE_CROSS.md)
bu kararı daralttı. Son 48 konumda iki kontrole göre seçilen bantların
%2,45'i ve %3,30'u değişti; dil kaybının baskın nedeni seçim mi, hesap mı
ayırt edilemedi. Aynı bantlarda yalnız 32 kapıyı BF16'ya döndürmek
PPL'yi %0,213 artırdı (%95 aralık: +%0,030 ile +%0,397). Bu, tam BF16
model veya eşit baytlı hız karşılaştırması değildir. Mistral'de sıradaki
soru kapıları daha da hassaslaştırmak değil, aynı aktarım bütçesini ileri
besleme bloğunun genişleten ve daraltan matrisleri arasında nasıl bölmek
gerektiğidir. Bu sonuç diğer iki model ailesi için kanıt sayılmaz.

**Yayın için bağımsızlık sınırı:** WikiText'teki 32 decode istemi 27
makaleye ait; bu 27 makalenin tamamı önceki panelde de var. 512 pencerelik
panel ile daha önceki QLang paneli birlikte aynı test dosyasındaki 60
makalenin tamamına dokunmuş. Aynı dosyadan yeni token pencereleri seçmek
makale düzeyinde bağımsız doğrulama sağlamaz. Yeni makalelere genelleme
iddiası için bu dosya dışından, önceden dondurulmuş bir belge kümesi
gerekir. Bu denetim kabul eşiğini veya seçilen istemleri değiştirmedi.
[Belge sınırları ve yeniden sayım](MISTRAL_MC1_DECODE_HISTORY.md#which-wikitext-articles-do-these-histories-cover)

Granite için [tam modelde yeni dosya yerleşimi](GRANITE_FLAT_CONTROL.md#result-same-full-model-outputs-134-fewer-expert-file-bytes)
iki istem paneli ve iki bellek bütçesinde aynı kuantize çıktıyla decode
başına uzman dosyası okumasını %13,42–13,43 azalttı. Başarılı okuma sayısı,
H2D ve motorun tepe GPU tahsisi değişmedi. Bu, seçilen uzmanları ve eksik
kademeleri gerektiğinde yükleme fikrine sistem kanıtıdır; dış motora göre
hız veya BF16'ya göre kalite üstünlüğü değildir.

[Sekiz tam model zamanlaması](GRANITE_FLAT_CONTROL.md#result-compact-ahead-saves-file-bytes-but-loses-the-latency-clock)
bu ayrımı gösterdi: aynı ön okuma ve aynı skorlarla kompakt okuyucu dar/geniş
bütçede ortalama %9,73 / %8,66, p95'te %11,85 / %11,51 **yavaşladı**.
İki grup ve iki bütçedeki [6+2 kontrolü](GRANITE_SIX_PLUS_TWO.md) de W6/W8
iş yükünde dört kademeye özgü bayt avantajı olmadığını gösterdi: gerçek
banka 1.224 MiB, aynı rota ve yerleşimde modellenen dosya/H2D baytları eşit.
6+2 için tam model süresi ölçülmedi. Makalede dosya küçülmesini hızlanma,
önek sayısını da tek başına yenilik kanıtı olarak kullanmayın.

[Diskte kalan düşük sıralı uzmanlara W4 verme deneyi](GRANITE_DISK_W4.md)
bu denkliğin nerede bozulduğunu gösterdi. Adayın kendi rotalarında 6+2
kontrolüne göre modellenen uzman dosyası okuması %7,46–7,49 azaldı.
Tam modelin GPU dil testinde W6/W8'e göre %1 kalite marjı her durumda
korundu; BF16'ya göre B panelinde üst sınırlar +%1,299 ve +%1,367'ydi.
W6/W8 kontrolü de B'de tek başına +%1,139 üst sınırla marjı geçemiyordu.
Bu aday için BF16'ya göre kaliteyi koruma veya hızlanma iddiası yok.

| Soru | Gerekli kanıt | Yeterli olmayan |
|---|---|---|
| Paket doğru mu? | Tüm öneklerde yoğun referansla eşlik; tek base ile çalışma; aktif KV GPU'da. | Sadece dosya özeti |
| Dil kalitesi korunuyor mu? | İki ayrı metin panelinde üretim W4'üne karşı eşlenik NLL farkının tek yönlü %95 üst sınırı ≤ ln(1,01) nat/token (en çok %1 göreli PPL maliyeti). | Q/K/V MSE'si, rota eşliği veya birkaç aynı greedy token |
| Sisteme faydası var mı? | Kaliteyi geçen **aynı** sürümle gerçek SSD→RAM→GPU üretimi, iki bütçede aynı dış kontrole karşı ölçüm. | Farklı sürümlerin en iyi hız ve kalite değerlerini birleştirmek |
| Aktarılabiliyor mu? | Klasik yoğun Transformer ve farklı eğitilmiş MoE'de tam model deneyleri; ikinci GPU/depolama yapılandırması. | Aynı mimariyi başka hosta kurmak veya sentetik iz oynatmak |

**Granite, paket düzeni:** [Aynı ağırlıklarda üç kontrol ve yeni biçim](GRANITE_FLAT_CONTROL.md).
GPU 0'da iki gerçek yönlendirme konumunun her birinde, uzman verisi önbellekte
yokken dosya okuması 291 → 252 MiB düştü; H2D 252 MiB kaldı. Tek bir
dört aşamalı banka, 1.224 MiB ile iki ayrı W6/W8 bankasının (2.160 MiB) okuma miktarına
ulaştı. 768 seçili matris ve dört hassasiyette 16 ek kontrol eşleşti.
Bu dosya biçimi sonucudur, tam model gecikmesi veya yeni bir PPL sonucu değildir.

**Marian, ikinci test paneli:** [256 yeni cümledeki fiziksel karşılaştırma](MARIAN_UNSEEN_STATIC.md)
dinamik yolun statik decoder'a karşı hedef-token kaybı kazanımını tekrarladı
(−0,001475 nat/token; tek yönlü %95 üst sınır −0,000436). Serbest çeviride
chrF2 farkı +0,131 puan, alt sınır −0,152: çeviri kalitesi üstünlüğü
tekrarlanmadı, birleşik kalite koşulu geçmedi. Bu panel öncekiyle cümle
ve token dizisi paylaşmıyor; içerdiği 59 belge ise önceki panelde de var.
Sekiz karşı dengeli RTX 4090 ölçümünde aynı 320 MiB tahsis sınırında tek
encoder bloğunu GPU'da tutmak ilk token süresini statikte %16,13,
dinamikte %14,17 azalttı. Aynı yerleşimde tam çevirinin ortalaması
statikte 215,36, dinamikte 338,35 ms: yerleşim sonucu her iki decoder'da
tekrarlandı, dinamik kuantizasyonun hız üstünlüğü doğrulanmadı.

**Son dış kontrol:** Mistral’de yalnız 32 aşağı projeksiyonun W6/W8
iyileştirme paketlerinin kodlaması değişti; bayt bütçesi aynı kaldı.
[Bu aday](MISTRAL_DOWN_CELLS.md) 65.536 hedef tokenda hem eski HARP-Q'ya
karşı iyileşme hem de Q4_K_M'ye karşı %1 kalite marjı koşulunu geçti.
Q4'e göre tek yönlü üst sınırlar WikiText'te +%0,030, Shakespeare'de
−%0,353. WikiText'te Q4'ten üstünlük kanıtlanmadı. Aynı adayın tam
modelde eş-bütçeli gecikmesi henüz ölçülmedi. İki istemde de dört token
ve fiziksel olarak seçilen paketlerin tamamı referansla eşleşti. Son
geçmişi baştan hesaplayan referans, WikiText'te kendi ilk sırasını bir
kez değiştirdi; birincil sıralama şartı bu yüzden başarısız. Kararın
verildiği andaki referansla 1.216/1.216 sıra eşleşti. Bu ikincil
tanı aynı iki istem hakkındadır, bağımsız bir hız deneyi değildir.

İki yeni istemde de aynı ayrım görüldü; [bağımsız tekrar](MISTRAL_MC1_REPLICATION.md)
geçmişten yeniden hesaplanan sıraya göre birleşik testi geçmedi.
[Taban paketlerinin aktarım deneyi](MISTRAL_BASE_TRANSPORT.md) ayrı bir
sonuçtur: tüm adımda modellenen H2D kazancı %6,686; yedi gerçek matriste
GPU açma kayıpsız ama ham kopyadan yavaş. Bu açıcıyla uçtan uca hız
kazanımı yoktur denemez, çünkü model koşulmadı; eldeki operatör ölçümü
onu entegre etmek için gerekçe sağlamıyor.

Doğrudan projeksiyon içinde okunabilen [MB1](MISTRAL_MASK_BASE.md)
ise tüm sayısal kontrolleri geçti. Yedi gerçek aktarımda bayt %4,876
azaldı; aktarım + hesap süresi ortalamada 2/4 GiB için yalnız
0,026 / 0,040 ms düştü. Her bütçede dört turun üçü daha hızlıydı:
önceden belirlenen tutarlılık koşulu sağlanmadı. Bunlar aynı yedi
matrisin zamansal tekrarlarıdır; uçtan uca token hızı ölçülmedi.

**Önceki aday:** Mistral'de ilk 16 tokenla iki yerleşim arasından seçim,
geliştirmedeki kazanımı iki kaynağa taşımadı. Q4_K_M'ye karşı tek yönlü
üst sınır WikiText'te +%1,116, Shakespeare'de +%0,769; sürekli dinamiğe
göre iki ortalama da kötüleşti. [Kural ve tüm sonuçlar](MISTRAL_WINDOW_POLICY_FLOOR.md).
[Eş-baytlı Mistral kodlaması](MISTRAL_RESIDUAL_CELLS.md) geliştirmede W6
ağırlık hatasını %49 düşürdü; dil puanı dinamikte iyileşirken sabit
sayfalarda kötüleşti. Çapraz deney kazanımın değişen sayfalardan değil,
dinamik sayfalara uygulanan kodlamadan geldiğini destekliyor. Dış test
açılmadı; sistem genelinde kalite üstünlüğü gösterilmiş değil. Granite'te ise her
adımda uzmanların yalnız dörtte biri seçilse de 64 konumda ortalama
uzman paketi baytlarının %89,12'sine dokunuldu. [Bu oran](GRANITE_REQUEST_COVERAGE.md)
aynı anda gereken bellek değildir; Marian için de bir tahmin değildir.

## İki hazır istek: mimariler arası sınır

**Tek istek için en güçlü ölçüm farklı bir mekanizmadan geliyor.**
[Granite'in 64 konumlu deneyinde](GRANITE_FULL64_AHEAD.md) yönlendiricinin
zaten seçtiği sıradaki uzmanın dosya okumasını mevcut hesapla örtüştürmek,
aynı baytları ve aynı çıktıları koruyarak iki bütçede ortalama token adımı
gecikmesini %24,94 / %21,51 düşürdü. Buna karşılık, [yalnız ilk 16 tokenla
bellekteki uzmanları değiştirmek](GRANITE_PROMPT_SLOTS.md) dört koşulun
hiçbirinde %5 dosya tasarrufuna ulaşmadı. Ne bu simülasyon ne de tek GPU'daki
ölçüm Mistral veya Marian için aynı sonucu gösterir.

Granite'te [eşit RAM ile iki uzman yerleşiminin karşılaştırması](GRANITE_HOST_ADMISSION.md)
da sınırı gösterdi. İki eski GPU panelinin her iki bütçesinde ölçülmüş
sabit uzman yerleşimi, aynı rotalarda simüle edilen LRU'dan %10,87–16,15
az dosya baytı istedi. Bu bir ek GPU hız ölçümü değil. O tokenda sırası
henüz gelmeyen seçili uzmanları koruyan LRU bile sabite göre dört koşulun
hiçbirinde önceden istenen %5 tasarrufu vermedi.

Granite'te [her katmandan bir tam W6 ön eki yerine iki W8 eki
tutmak](GRANITE_RETAINED_SUFFIX.md) çağrı sayısını düşürdü, ama
dosya baytını %3,89–4,90 **artırdı**. Aynı toplam RAM'i [katmanlar
arasında eğitim izine göre dağıtmak](GRANITE_GLOBAL_RESIDENCY.md)
daha iyi çalıştı: GPU'ya giden bayt aynıyken dosya %0,69–0,88 azaldı.
Bu dondurulmuş harita %5 eşiğini geçmedi. Aynı GPU yerleşimiyle,
gelecek rotalar bilinse dahi bu ailede sekiz isteme ortak en iyi
değişmez harita dört koşulda en fazla %1,55–3,82 kazandırıyor.
Bu, istek boyunca değişebilen bir önbellek ya da farklı bir biçim
için sınır değil; yeni bir MoE gecikme ölçümü de değil.

Bu soru tek kullanıcının token gecikmesinden farklı: aynı anda hazır iki
istek aynı fiziksel ağırlık önekini istiyorsa, ikinci kopyayı okumamak
toplam üretimi artırıyor mu?

- [Yoğun Mistral](MISTRAL_TWO_READY.md): HARP-Q'nun aynı önbellekli
  seri hizmetine göre iki bütçede toplam token/s arttı. Tek isteğin
  ardışık token gecikmesi düşmedi. [Kalite testini geçen MC1 sürümünde](MISTRAL_MC1_TWO_READY.md)
  iki isteğin tüm skorları ve sayfa sıraları da korundu. Dosya okuması
  %43,82 / %34,96; GPU'ya gönderilen bayt iki bütçede de %44,89 azaldı.
  Bu ikinci deneyde hız ölçülmedi; önceki sürümün zamanını MC1'e atfetmeyin.
  İkinci istem gerçekten iki token sonra gönderildiğinde aynı doğrulukla
  altı geçiş gerekti; dosya %21,91 / %17,48, H2D %22,44 azaldı.
  Aynı gecikmiş geliş düzeninde sekiz yeni MC1 ölçümü, iki isteğin bitişini
  2/4 GiB'de %13,31 / %12,47 öne çekti. Ancak ilk istemin bitişi
  %38,80 / %36,77 gecikti; önceden konan %10 sınırı geçilemedi.
  Zaman farkının %98,2 / %96,4'ü ilk istemin ikinci ve üçüncü tokenı
  arasındaydı. Bu, toplam hizmet süresi ile tek istemin gecikmesinin
  neden ayrı raporlanması gerektiğine ilişkin aynı-sürüm kanıtıdır.
  Farklı uzunluktaki iki isteği dolgusuz işleyen yeni MC1 yolunda
  8 doğrulama ve 8 bağımsız zamanlama koşusunda skorlar ve paketler
  seri referansla birebir eşleşti. Toplam süre %13,92 / %11,33 azaldı;
  ilk istek %13,05 / %17,30 gecikti, dolayısıyla aynı %10 sınırı yine
  geçilemedi. Ağırlık paylaşımından doğan kazancı, dinamik kuantizasyonun
  statik seçiciye üstünlüğü olarak raporlamayın. [Aynı MC1 ile sabit
  seçici kontrolünde](MISTRAL_MC1_STATIC_CONTROL.md) ise aynı ağırlık ve
  aynı sayfa bütçesinde dinamik seçim WikiText / Shakespeare PPL'sini
  %0,926 / %1,468 azalttı (tek yönlü %95 üst sınır −%0,726 / −%1,313).
  Dinamik yol dış Q4'e göre %1 kalite marjını ikisinde de geçti; sabit
  yol Shakespeare'de geçemedi. Aynı sürümde 14 fiziksel doğrulama ve
  16 zamanlamada **sabit** seçici iki istemde ilk tokenı %17,91 / %16,59
  erken verdi (2/4 GiB host RAM). Sabit yol istem başında dosya/H2D'den
  885 MiB kazandı; sonraki tokenlarda bayt eşitken ortalama aralık
  %7,99 / %0,41 kısaldı. Bu bir kalite–gecikme ödünleşimidir;
  iki istemden bütün modellere hız üstünlüğü çıkarılamaz.
  İlk 16 konumu sabit, devamını dinamik seçmek de iki kalite şartını
  karşılamadı: 4.096 geliştirme hedefinde sürekli dinamiğe göre PPL
  +%0,912 (üst sınır +%1,403), sürekli sabite göre −%0,034 (üst
  sınır +%0,159). Ters sıranın da çalıştırıldığı dört karşılaştırmada
  devam konumlarındaki etkiler sıfırdan ayırt edilemedi. Hibritler için
  eşdeğerlik, dış veri sonucu veya hız kazanımı iddia edilmiyor.
  Sonraki sekiz ayrı istemde her iki fiziksel yol kendi referansının
  dört tokenını da verdi. Kararın verildiği andaki **paket sırası** da
  istendiğinde iki RAM sınırında sabit yol 8/8, dinamik yol 3/8 geçti.
  Dört istemde yalnız sıra değişti. Shakespeare satır 64'te ise iki
  konum/katmanda okunan sayfa kümesi gerçekten değişti. Bu yüzden
  hız karşılaştırması sekiz isteme değil, sadece üçüne uygulanabilir;
  iki RAM sınırı bağımsız istem sayısını artırmaz.
  24 yeni zamanlamada sabit yol her üç geçerli istemde de ilk tokenı
  ve dört tokenın tamamını daha erken verdi. Sonraki tokenların
  ortalamasında ise 4 GiB'de üç istemin ikisinde **dinamik** yol
  daha hızlıydı. Shakespeare'deki iki gerçek paket değişimi, aynı
  aktivasyonda farklı sıralamadan değil, sıralamadan önce oluşan
  sayısal farktan kaynaklandı. Dört kopyalı tampon tasarımı her
  istemde %5 aktarım tasarrufu koşulunu karşılamadı; hız deneyi açılmadı.
  Tek bir [tanı müdahalesi](MISTRAL_MC1_LAYER20_INTERVENTION.md) ile
  20. katmanın son bandını 81 yerine 172 yapınca 21. katman kendiliğinden
  referansa döndü. Bu, önceden doğru bandı bilmeyen bir seçici değildir.
  [Gerçek akış ile aynı genişlikte Q4 karşılaştırmasında](MISTRAL_MC1_PHYSICAL_PROMPT_Q4.md)
  müdahalesiz dinamik yolun göreli PPL'si WikiText'te −%1,15,
  Shakespeare'de +%12,37 oldu (her birinde dört istem × 16 hedef).
  Bu kısa panel genelleme için küçük; tam pencere kalite sonucuyla
  karıştırılmayacak. Sonraki 32 istem/kaynak önceden sabitlendi.
- [Granite MoE](GRANITE_SEVEN_PAIRS.md): pilot hariç yedi çiftin
  yedisinde iki istek sırasıyla da kazanç var; aynı logit ve uzman
  rotalarıyla toplam üretim +%21,9 / +%15,3. Dosya tasarrufunun
  %94,5 / %92,8'i W6 önekinden. Tek isteğin token aralığı uzuyor.
  Bunlar BF16 kalite eşdeğerliği veya dış motor üstünlüğü değil.
  [İkinci istek ilk tokendan sonra geldiğinde](GRANITE_STAGGERED.md)
  ayrı tutulan gerçek pilot çiftte dosya ve GPU aktarımı yine azaldı.
  Dar bütçede toplam üretim iki sırada da arttı; geniş bütçede ters sırada
  %2,00 düştü. İlk isteğin tamamlanması uzadı. Yedi çiftin gecikmeli
  trafik tahmini, bu yedi çiftte ölçülmüş hızlanma anlamına gelmiyor.
- [Klasik encoder–decoder Marian](MARIAN_TWO_READY.md): 256 çevirinin
  doğrulanmış izlerinde aynı bandı istemek tek başına yetmedi.
  Sıcak seri önbelleğe karşı dört senaryonun hiçbiri iki yönlü %10
  trafik eşiğini geçmedi. Bu yerleşim için çift-istek GPU hız deneyi
  açılmadı. Bu, çeviri kalitesi hakkında yeni bir ölçüm değil.
  [Tek gerçek GPU yuvasında](MARIAN_CACHE_HEADROOM.md) her band değişiminde
  kopyalama zorunlu; aynı sıra ve bütçede silme kuralı bu sınırı düzeltemez.
  [Encoder katmanlarını kaynak başına bir kez yüklemek](MARIAN_STREAMED_ENCODER.md)
  farklı bir kazanım verdi: 12 cümlede tüm ara çıktılar aynı kalırken yalnız
  encoder'ın tepe GPU tahsisi 60,13 MiB düştü. Bedeli cümle başına 75,67 MB
  dosya okuması. Ardından **tam çeviri** aynı kuantize decoder ile 256 WMT
  kaynağında doğrulandı: 17.464 tokenın tam skorları ve 104.784 paket seçimi
  aynı, tepe PyTorch GPU tahsisi 358,92 → 286,77 MiB (−%20,10). Kaynak
  başına 72,16 MiB ek encoder okuması, hedef üretiminde sıfır encoder okuması.
  [Ayrı dört gecikme koşusunda](MARIAN_STREAMED_ENCODER.md#clock-result-the-ram-to-gpu-pipeline-does-not-make-this-encoder-faster)
  ilk token ortalaması 10,77 → 63,44 ms; sonraki token aralığı
  5,816 → 5,911 ms; cümle başına toplam süre %14,71 arttı.
  İki sırada da aynı yön görüldü. [Zorlanan 336 MiB PyTorch sınırında](MARIAN_STREAMED_ENCODER.md#capacity-result-one-placement-finished-the-panel-at-336-mib)
  yerleşik encoder ilk kaynakta durdu; akışlı yol 256/256 kaynağı bitirdi.
  448 MiB sınırında ikisi de 256/256 bitirdi. Bu bir bellek–gecikme
  takasıdır; FP32 kalite denkliği veya cihaz genelinde VRAM iddiası değildir.
  Aynı 336 MiB sınırında, altı encoder bloğundan 0/2/4'ü yalnız ilk
  istenişte RAM'e almak da fiziksel olarak doğrulandı. 256 çeviride
  encoder dosya okuması 1.536'dan 771'e düştü (19,371 → 9,724 GB);
  aynı büyüklükte üç yuvalı LRU hiç isabet alamadı. GPU'ya taşınan
  baytlar ve 17.464 tam skor satırı değişmedi. Her iki önbelleğin de
  ek maliyeti hizalama dahil 37.838.847 bayt sabitlenmiş RAM.
  [Ayrı altı zaman koşusunda](MARIAN_STREAMED_ENCODER.md#clock-result-fewer-reads-and-a-shorter-first-token-wait-below-the-joint-target)
  seçici yerleşimde ilk token ortalaması 57,52 ms, önbelleksiz 63,77 ms,
  LRU'da 66,07 ms oldu. Seçici yol iki turda da hızlıydı; ancak
  önbelleksiz kontrole göre ilk turdaki %9,01 düşüş, her tur için
  koyduğumuz %10 eşiğine ulaşmadı. **Birleşik hız koşulu geçilmedi.**
  Sonraki tokenlar için tutarlı hızlanma yok. Sonuç: akışlı modelin
  dosya gereksinimi azaldı; tamamen GPU'da duran modeli geçti demiyoruz.
  [Ayrı bir yerleşim deneyinde](MARIAN_ONE_GPU_BLOCK.md) RAM'deki üç
  bloğu değiştirmeden blok 1'i ilk talepten sonra GPU'da tuttuk.
  336 MiB sınırında referansın tüm skorları ve paket kararları korundu.
  256 cümlede encoder okuması 771 → 516, RAM→GPU kopyası 1.536 →
  1.281 oldu. Decoder dahil dosya baytı %28,10, H2D %14,96 azaldı.
  Tepe ayrılmış GPU belleği 314 → 328 MiB; bu kez aynı tavan altında
  **daha fazla bellek kullanıldı**. Bu doğruluk koşusu zamanlanmadı.
  Sınır 320 MiB'ye indirildiğinde ikisi de yine
  256/256 çeviriyi aynı skorlar ve aynı aktarım sayılarıyla bitirdi.
  Blok 1 GPU'dayken tepe rezervasyon bu kez tam 320 MiB oldu.
  Daha uzun bağlam veya başka bir GPU için aynı sonucu varsayamayız.
  [İki bütçedeki sekiz eşlenik zamanlama koşusu](MARIAN_ONE_GPU_BLOCK.md#warm-clock-result-first-token-gate-passed-at-both-caps)
  bu yerleşim için hız sorusunu da yanıtladı. Üç RAM yuvası aynıyken
  blok 1'i GPU'da tutmak, 320/336 MiB'de ilk token ortalamasını
  **%14,86 / %14,60**, tamamlanan çeviri ortalamasını **%3,15 / %1,89**
  düşürdü. İki bütçede de ilk token p95'i iyileşti. Sonraki tokenlarda
  iki bütçeye yayılan hız üstünlüğü yok. Aynı kuantize modelin iki akış
  yerleşimi arasındaki bu sonuç, dış motor üstünlüğü değildir.

Yayın için savunulabilir aday iddia, *hangi erişim deseninde aynı
paketi iki kere okumamanın işe yaradığıdır*. Üç aileyi tek bir
“hızlanma” ortalamasında birleştirmeyin. Eşit kalitede dış karşılaştırma,
uzun istekler ve bağımsız donanım doğrulaması hâlâ ayrı gereksinimler.

**Granite kalite güncellemesi:** [128 baytlık W6 kalibrasyonu](GRANITE_W6_CENTROIDS.md)
iki geliştirme panelinde BF16'ya göre %1 PPL üst sınırını geçti.
Eski dinamik W6/W8'e üstünlük yalnız A'da doğrulandı, B'de değil.
Bu yüzden bu kalite sonucunu eski sürümün hızlı GPU hizmetiyle birleştirip
tek bir kalite–bellek–gecikme noktası olarak raporlamayın.

## Tam yoğun Mistral karşılaştırması

- Birincil dış kontrol: aynı checkpoint'ten üretilmiş, sürümü sabitlenmiş
  llama.cpp Q4_K_M. Kalite için özgün checkpoint, statik RTN ve kalibre
  GPTQ-W4; mekanizma için sabit-prefix ve sabit offload kontrolleri.
  Aynı ayar bütçesi, yalnız geliştirme verisinde yerleşim seçimi.
- Tarihsel Mistral zarfları: **2 ve 4 GiB toplam host RAM, sıfır swap;
  2.560 MiB GPU istemci tavanı**. GPU paket rezervasyonu bunun yerine
  geçmez. Sayfa cache'i, süreç/cgroup zirvesi, native tahsisler,
  PyTorch/ggml, KV, çalışma alanı ve tepe VRAM raporlanır. WSL'de sınır
  kanıtlanamazsa oradan yalnız kalite sonucu; bütçeli hız için yerel Linux.
- Kalite: panel başına en az 64 ayrı metin × 64 gerçek hedef. Önceki
  kalibrasyon/teşhis aralıkları dışarıda, ikinci panel farklı bir metin
  kaynağından. Zaman: panel başına en az 32 istek, üç dengeli sıra tekrarı,
  batch 1; aynı horizon, aynı soğuk/sıcak tanımı. Erken EOS, OOM ve hatalar
  korunur. Aynı token geçmişi ve serbest üretim ayrı raporlanır.
- Her iki panel × her iki bütçede ortalama sıcak ms/token en az %10 daha
  düşük ve yeni/rakip oranının tek yönlü %95 üst sınırı <1; p95 ile soğuk
  TTFT oranlarının üst sınırları ≤1,05. p50 ayrıca bildirilir. Bütün isteği
  tekrarlarıyla birlikte eşlenik örnekle. SSD fiziksel/doğru işe yarayan
  baytlar ve H2D ölçülür; SSD tasarrufu ancak gerçekten azalmışsa bildirilir.
- Toleranslı başarı **pratik eşdeğerlik ve hızlanma** demektir; matematiksel
  Pareto üstünlüğü değil. Daha güçlü iddia bütün karşılaştırılan maliyetlerde
  kötüleşmeyi dışlamalı. [Kernel/H2D/fio ve okuma büyütme eşikleri](BENCHMARK_PROTOCOL.md)
  ayrıca raporlanır; model testi onları otomatik geçirmez.

## Sonraki aileler

Klasik Transformer-base iddiası için gerçek klasik yoğun mimari seç;
encoder–decoder ise encoder belleğini ve cross-attention KV'sini hesaba kat,
koşullu hedef NLL ile göreve özgü kaliteyi ölç. Başka bir decoder-only 7B
kendiliğinden orijinal Transformer-base değildir. MoE'de gerçek router,
paylaşılan uzmanlar ve seçilen uzmanların paket kayıtlarıyla **tam model**
gerekir. Tek blok veya bütün uzmanları önceden GPU'ya koymak yeterli değil.
Model revizyonu, lisans, veri ve disk bütçesi geçişten önce sabitlenir.
Bu belge yeni model indirmez.

Yayın deneylerinin [dosya kimlikleri](evidence/publication-assets.sha256):
WSL alım kayıtları, İngilizce→Almanca WMT24++ için tek dosyayı (844.048
bayt), IBM Granite için iki ağırlık shard'ı ve yedi yardımcı dosyayı
(toplam 2.671.380.438 bayt) kapsıyor. Liste sabit yayıncı revizyonlarını,
gerçek içerik SHA-256'larını ve alım kaydının özetini verir; veri veya
ağırlık içermez. Yeni Mixtral shard'ı bu alımın parçası değildir.

**30 Kasım 2026 — kapıların durumu (eşikler değişmedi).** Aynı sekiz-sayfa
Mistral politikası [WikiText](MISTRAL_512_CONFIRM.md) ve
[Shakespeare](MISTRAL_SECOND_SOURCE.md) üzerinde Q4_K_M karşısında %1 PPL
sınırını geçti; iki bloklama yönteminin en yüksek üst sınırları sırasıyla
+%0,271 ve +%0,529. Bu, dış kontrolle **kalite** satırını karşılıyor.
İki bütçede aynı rakibe karşı gerçek üretim gecikmesi ve ikinci donanım
doğrulaması açık. [Marian'daki hızlanma](MARIAN_CACHE_CLOCK.md) önbelleksiz
dinamik yola, [Granite'teki hızlanma](GRANITE_CONTEXT32.md) aynı motorun
diğer fiziksel paket düzenine göre. İkisini dış kıyasın yerine koyma.

Marian'da [sekiz eşlenik GPU koşusu](MARIAN_POLICY_CLOCK.md) sonucunda
dinamik yol, belleğe başta yerleştirilen statik yola göre cümle başına
%95,3, aynı geçmişteki devam çağrısı başına %90,4 daha uzun sürdü.
Aynı paneldeki +0,341 chrF2 kazanımının bir gecikme bedeli var.
Granite'ta [seçilen uzmanın iki projeksiyonunu eşleme](GRANITE_EXPERT_PAIR.md)
gerçek tam modelde iki bütçede de decode okuma çağrılarını yarıya
indirdi; aynı baytlar aktarıldı, 256 üretilen token ve tüm skorlar
korundu. [Bağımsız hız sınaması](GRANITE_PAIR_CLOCK.md) ayrı bir kapıdır.

[Mistral'ın gerçek paket yolu](MISTRAL_MICRO_HOST_ADMISSION.md) iki kısa
girdide 2 ve 4 GiB toplam host kotasında, swap olmadan aynı çıktıyı verdi.
Dar kotada sıcak konum başına dosya okuması 2,05 katına çıktı; GPU'ya kopyalanan
bayt değişmedi. Bu yalnızca **host RAM** koşulunu sınar: 2.560 MiB toplam GPU
istemci kotası ve dış rakibe karşı gecikme kapıları henüz geçilmedi.

[İstemi katman başına tek geçişte hazırlama](MISTRAL_LAYER_PREFILL.md) iki
16-tokenlık istemde aynı kotalarda doğrulandı. Zorunlu ağırlıkları her girdi
konumu için yeniden okumadan, ama ek sayfaları her konumda bağımsız seçerek
ilk çıktı için 5,902 GB dosya okundu. Bu değişiklik **sonraki tokenların**
dosya faturasını düşürmez; çalışır bir ilk-token optimizasyonu iki bütçede
dış rakip karşısında sıcak decode üstünlüğünün yerine geçmez.

**Son doğrulama:** [Granite tam model GPU saati](GRANITE_PAIR_CLOCK.md#result-consistent-gains-short-of-the-registered-10-threshold)
iki bütçede de 16/16 istemin hızlandığını gösterdi. SSD dosyası için yapılan
okuma çağrıları yarıya indi, baytlar değişmedi; ortalama %7,03 / %6,84 ve
p95 %6,87 / %6,36 azaldı. Ön kayıtlı %10 eşiği **iki bütçede de geçilmedi**.
Bu bir dağıtım düzeni karşılaştırmasıdır, harici rakibi geçme sonucu değil.
[Mistral'da gerçek HARP ve Q4 istemcileri](MISTRAL_NATIVE_PAYLOAD.md#result-actual-candidate-and-actual-q4-client-identified-on-wsl)
iki RAM sınırında aynı istemle doğrulandı; bütün istemciyi kapsayan GPU kotası
ve aynı koşullarda dış hız ölçümü halen açık.

Mistral için [eşit soğuk başlangıç](MISTRAL_NATIVE_PAYLOAD.md#result-both-actual-engines-started-with-zero-guest-resident-weight-pages)
WSL'de her iki RAM bütçesinde doğrulandı: model başlamadan HARP-Q'da
1.443.625, Q4_K_M'de 1.066.514 dosya sayfasının hiçbiri misafir Linux
önbelleğinde değildi. İki motor da kendi önceki çıktısını korudu. Bu,
disk denetleyicisinin önbelleğini veya istemci VRAM tavanını ölçmez.

[Pencere bazında kalite denetimi](MISTRAL_SECOND_SOURCE.md#secondary-analysis-does-the-panel-average-hide-losses-on-individual-windows):
Mistral'ın ortalama PPL sonucu her metinde %1 güvence değil. Q4_K_M'ye
göre %5'ten fazla PPL artışı, WikiText'te 62/512 ve Shakespeare'de 92/512
pencerede görüldü. Aynı pencerelerin 51 ve 78'inde önceki tek-sayfa seçimi
de bu kaybı gösterdi. Eşit bütçeli statik seçime göre %5'ten büyük kayıp
ise yalnız 1 ve 0 pencerede görüldü. Bunlar aynı panellerin ikincil
analizidir; birincil ortalama-kalite kararını veya gecikme eşiğini değiştirmez.

**WSL dağıtım yerleşimi kontrolü:** [Q4_K_M'de 14 ve 33 GPU katmanı](MISTRAL_HYBRID_QUALITY.md#result-offload-placement-did-not-change-the-quality-conclusion)
iki sabit panelin 65.536 hedefinde aynı ham skorları verdi. Yükleyici
tamponları farklıydı. Bu yüzden HARP-Q'nun hibrit kontrole göre ortalama
kalite kararı da değişmedi. Uzun, token-token SSD yürütmesi ve eşit
toplam VRAM altında hız karşılaştırması bu deneyin kapsamında değil.

[64-konumluk fiziksel doğrulama](MISTRAL_TEACHER64.md#result-identical-across-ram-budgets-not-always-equivalent-to-dense-inference):
iki doğrulama satırında gerçek paket yolu 2 ve 4 GiB host sınırlarında
bit düzeyinde aynı skorları verdi. Buna rağmen yoğun referansla sayfa
kümesi ve skor eşliği WikiText satırında geçmedi (11 konum–katmanda
değişim); Shakespeare satırı geçti. Bu, geniş panel kalite sonucunu
geçersiz kılmaz, ama gerçek dağıtımın o sonucu her metinde aynen yeniden
ürettiğine kanıt sayılamaz. Dış rakiple bellek eşlemeli hız iddiası yok.

[Sayfaları sabitleyen nedensel kontrol](MISTRAL_PAGE_CLAMP.md#result-prefill-choices-explain-most-of-this-wikitext-rows-error):
WikiText örneğinde yalnız ilk 16 konumun sayfalarını yoğun referansla
eşlemek, kalan 48 konum otonomken en büyük logit hatasını %99,45 düşürdü.
Yalnız devamı eşlemek başlangıçtan taşınan hatayı silmedi. Bu, dağıtım
modunda elde edilmiş bir iyileşme değil. Gerçek otonom yolun başka
pencerelerdeki karşılaştırması [ayrıca kayda alındı](MISTRAL_PHYSICAL_SENTINELS.md).

[Sekiz otonom fiziksel pencere](MISTRAL_PHYSICAL_SENTINELS.md#result-all-eight-streamed-histories-passed-the-q4-comparison-depends-on-the-text)
4 GiB host kotasında yoğun referansla sayfa kümesi, top-1 ve logit
toleransı kontrollerini geçti. Dört pencerelik alt kümelerde fiziksel PPL
Q4_K_M'ye göre WikiText’te %0,761 düşük, Shakespeare’de %2,506 yüksek.
Aynı alt kümelerde yoğun HARP sonucuyla neredeyse aynı fark görüldü.
Böylece bu satırlarda paketli yürütme doğrulandı; geniş fiziksel kalite,
serbest üretim genellemesi veya eşit bütçede rakibe karşı hız henüz kanıtlanmadı.

[İki yeni istemde serbest üretim](MISTRAL_AUTONOMOUS_GENERATION_PLAN.md#result-both-prompts-kept-the-same-16-token-continuation-at-both-ram-limits)
testinde paketli Mistral her iki RAM bütçesinde de bağımsız kuantize
referansın 16 tokenını kendi geçmişinden üretti. Dört kolun hepsi geçti;
seçilen sayfalarda ve sıralarında değişiklik yoktu. 2 GiB yerine 4 GiB
host RAM, devam adımı başına mantıksal dosya okumasını %51,2 düşürdü;
H2D değişmedi. Bu iki örnekte mekanizma çalışıyor. BF16 kalite eşliği,
eşit toplam VRAM'de Q4_K_M'ye karşı hız veya eski WikiText hatasının
giderildiği sonucunu çıkarmıyoruz.

Granite tam modelinde [adım içi ölçüm](GRANITE_PHASES.md#result-the-host-spends-more-time-checking-expert-packets-than-reading-them)
iki bütçede de en büyük host maliyetini paket doğrulamasında buldu
(%65,54 / %61,94). [Sertifikalı çerçeve okuyucu](GRANITE_FRAME_CERT.md#result-certified-lookup-preserved-the-full-native-execution-in-both-budgets)
aynı ağırlıklarda seçilen uzmanları ve her iki bütçede 256/256 serbest
üretilen tokenı korudu. Ek host tablosu 1.572.904 bayt; dosya/H2D baytları
değişmedi. Yeni, ayrı 16 istemde [bağımsız süre deneyi](GRANITE_CERT_CLOCK.md)
iki bütçede de geçti: aynı HARP-Q okuyucusunun önceki doğrulamasına
kıyasla ortalama devam gecikmesi %45,94 / %45,76, p95 %43,04 / %44,11
azaldı. Her bütçede 16/16 istemde ortalama düştü. Eşit dosya/H2D
baytlarıyla elde edilen bu sonuç dış rakibe karşı hız veya kalite
kazancı değildir.

Klasik Marian'da [iki sıralı faz ölçümü](MARIAN_PHASES.md), aynı
959 devam konumunda, altı fc2 projeksiyonunun zamanının %34,98 /
%34,52'sinin seçilen paketli kodları almaya gittiğini gösterdi.
Bu, ölçülen tüm decoder süresinin yaklaşık %15'i. Dosya okuma ve
doğrulama bu bölgede birlikte ölçüldü. Henüz yeni bir hız kazancı
yok; sabit ağırlıkları önceden birleştiren kontrol hâlâ daha hızlı.

[Mistral tek blok puanlaması](MISTRAL_BLOCK64.md) gerçek seçili sayfalarla
iki metinde de aynı şekilli yoğun kuantize referansı geçti. Bilinen 64
girdide toplam dosya okuması 2/4 GiB bütçelerde %94,86 / %89,84 düştü.
Gelecekteki 48 girdiyi değiştirmek ilk 16 çıktıyı değiştirmedi. Bununla
birlikte WikiText'te token-token yola göre 11 seçili küme değişti;
Shakespeare'de sıfır. Serbest üretim kalitesinin veya hızının yerine
bu ucuz puanlayıcıyı koymuyoruz.

[Marian seçili paket açma deneyi](MARIAN_UNPACK.md) statik ve dinamik
yolları aynı 256 cümlede, iki sırada yeniden ölçtü. Eski dinamik yola
kıyasla çıktı ve trafik aynı kalırken serbest cümle ortalaması
470,15 → 411,81 ms, aynı hedefte devam çağrısı 7,114 → 6,325 ms oldu.
Statik kontrol 240,11 ms ve 3,714 ms: dinamik politika hâlâ daha
yavaş. Dosya okunan / okunmayan konumlar arasında tasarruf farkının
%95 aralığı −0,043 ile +0,070 ms; bu gruplar ayrı bir nedensel disk
deneyi değildir. Klasik Transformer için mekanizma ve iç hız kazanımı
var, dış rakibe karşı ortak kalite–bellek–hız üstünlüğü yok.

[Mistral katman sıralı puanlayıcı](MISTRAL_LAYER_REPLAY.md) ilk 16 ve
sonraki 48 konumu eski çevrimiçi yolla aynı işlem şekillerinde tuttu.
İki özgün geçmişte hem 2 hem 4 GiB RAM bütçesinde **bütün** skor bitleri
ve sıralı sayfalar eşleşti. 64 girdi için istenen dosya verisi iki
bütçede de 8,872 GB; eski yol 172,714 / 87,364 GB istiyordu. Gelecek
girdilerin bilindiği puanlamadır. WikiText'teki yoğun referans farkı
(11 seçili küme) aynen sürüyor. Serbest üretimde hız kanıtı değildir.

Ek sekiz geçmişte (4 GiB) 512 konumun tamamı aynı sonucu verdi:
16.384.000 skor ve 16.384 sıralı sayfa listesi çevrimiçi yol ile
birebir eşleşti. İstenen dosya verisi 698,91 → 70,98 GB.
Aynı dört WikiText / dört Shakespeare penceresinde eski Q4_K_M
karşılaştırması bu yüzden değişmiyor: göreli PPL sırasıyla −%0,76
ve +%2,51. Her metin kaynağı kendi belirsizliğiyle daha geniş ölçülmeli.

[Ön kayıtlı 64 pencere/kaynak deneyinin](MISTRAL_PHYSICAL_COHORT.md)
tamamını çalıştırmama kararı aldık. Shakespeare'de 0,0001 nat/token
sadakat sınırı korunursa Q4_K_M karşısındaki tek yönlü üst sınır en
iyi durumda +%1,167 oluyor; hedef +%1. Bu, gerçek nüfus kaybının
%1'den fazla olduğunu kanıtlamaz. İki RAM bütçesinde çalıştırılan
dörder yeni pencerede göreli PPL WikiText / Shakespeare için dış Q4'e
karşı +%4,74 / −%0,38; aynı sayıda bandı sabit tutan arşiv referansına
karşı −%0,39 / −%1,51. Girdiye bağlı seçim için kalite sinyali var;
dış rakibe genel üstünlük veya fiziksel sabit yola karşı hız kanıtı yok.
