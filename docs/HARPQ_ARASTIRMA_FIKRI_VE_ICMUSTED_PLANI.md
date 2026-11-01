# HARP-Q: Araştırma Fikri ve ICMUSTED 2026 Bildiri Hazırlık Planı

Tarih: 1 Kasım 2026

Belge türü: Kavramsal araştırma önerisi ve bildiri hazırlık planı

Hedef: 3rd International Conference on Multidisciplinary Sciences and Technological Developments — ICMUSTED 2026

Durum: Yazar değerlendirmesi için taslak; nihai kongre gönderimi değildir.

## 1. Bu belgenin amacı

Bu belge, büyük dil modeli ağırlıklarının GPU belleği, sistem belleği ve SSD arasında kademeli olarak yönetilmesine yönelik HARP-Q fikrini anlatır. Bir uygulama raporu veya deneysel başarı bildirimi değildir. Yalnız önerilen yaklaşım ve gelecekteki araştırma tasarımı ele alınır; deneysel ölçümler ve başarı iddiaları kapsam dışındadır.

Amaç; araştırma problemini tanımlamak, önerilen yöntemin nasıl çalışabileceğini açıklamak, benzer çalışmalardan ayrışması gereken noktaları belirlemek ve fikri ICMUSTED 2026 için bilimsel bir yöntem önerisine dönüştürmektir. Buradaki performans, kalite ve bellek beklentileri doğrulanmış bulgular değil, gelecekte sınanabilecek hipotezlerdir.

Çalışmanın kısa ifadesi şöyledir:

> Bir büyük dil modelini tek bir sabit hassasiyet düzeyinde ve tamamen GPU belleğinde tutmak yerine, ağırlıkları bağımlılıkları tanımlanmış temel ve artık-hata parçalarına ayıran; ihtiyaç duyulan parçaların GPU–RAM–SSD hiyerarşisinden seçilmesini bellek ve gecikme koşullarıyla birlikte ele alan bir araştırma çerçevesi önerilmektedir.

HARP-Q adı, **Hierarchy-Aware Residual Progressive Quantization** ifadesinin kısaltmasıdır. Türkçe karşılığı, **bellek hiyerarşisini gözeten artık-hata tabanlı kademeli kuantizasyon** olarak kullanılabilir.

## 2. Hangi problemi çözmek istiyoruz?

Büyük dil modellerinin çalıştırılmasında yalnız hesaplama gücü değil, ağırlıkların ve çalışma verilerinin nerede tutulduğu da önemlidir. GPU belleği hızlı fakat sınırlıdır. Sistem belleği daha geniş bir saklama alanı sağlayabilir, ancak GPU'ya veri aktarımı gerekir. SSD ise daha büyük kapasite sunar; buna karşılık erişim ve aktarım gecikmeleri hesaplama akışını sınırlayabilir.

Bu nedenle araştırma sorusu yalnızca “modeli nasıl küçültürüz?” değildir:

> Sınırlı GPU ve RAM kapasitesi altında, hangi ağırlık parçasını, hangi hassasiyetle, hangi bellek katmanından ve ne zaman getirmek daha uygundur?

Klasik kuantizasyon, bir ağırlığın temsilinde kullanılan bit sayısını azaltır. Bellek dışına taşıma, yani *offloading*, ağırlıkların bir bölümünü daha yavaş bir saklama katmanında tutar. HARP-Q fikri, bu iki kararı birlikte ele almayı amaçlar: ne kadar ayrıntı kullanılacağı ile bu ayrıntının nereden getirileceği birbirinden bağımsız düşünülmemelidir.

### 2.1. Çok diskli oyun benzetmesi

Fikrin başlangıç benzetmesi, büyük bir oyunun farklı disklerdeki bölümlerini ihtiyaç sırasına göre kullanmaktır. Model de yönetilebilir parçalara ayrılabilir; tüm parçaların aynı anda GPU belleğinde bulunması zorunlu olmayabilir.

Ancak benzetmenin önemli bir sınırı vardır. Yoğun (*dense*) bir dil modelinde her yeni token üretilirken katman ağırlıklarının büyük bölümü yeniden gerekir. Bir parçayı bir kez okuyup sonsuza kadar bırakmak genellikle yeterli değildir. Sürekli SSD erişimi sistemi yavaşlatabilir. Dolayısıyla önbellek, erişim sırası, aktarım miktarı ve tekrar kullanım araştırmanın merkezinde olmalıdır. Uzman karışımlı (*MoE*) modellerde ise yalnız seçilen uzmanların kullanılması farklı bir erişim düzeni oluşturur.

### 2.2. Neyi vaat etmiyoruz?

- GPU veya RAM kullanılmadan model çalıştırılacağını iddia etmiyoruz.
- SSD'nin GPU belleği kadar hızlı davranacağını varsaymıyoruz.
- Daha büyük bir modelin her koşulda hızlı ve kaliteli çalışacağını garanti etmiyoruz.
- “2-bit temel katman” ifadesinin tek başına kabul edilebilir dil modeli kalitesi sağladığını söylemiyoruz.
- SSD'den yükleme veya kademeli kuantizasyon fikrinin ilk kez bu çalışmada ortaya çıktığını ileri sürmüyoruz.

Önerinin amacı fiziksel bellek gereksinimini ortadan kaldırmak değil, sınırlı kaynakların kullanımını yönetilebilir ve ölçülebilir hâle getirmektir.

## 3. Önerilen yaklaşım

### 3.1. Ağırlıkları küçük bloklara ayırma

Bir ağırlık matrisi için başlangıç tasarım tercihi olarak `128 × 128` elemanlı bloklar (*tile*) düşünülebilir. Bu boyut nihai optimum olarak sunulmayacaktır; farklı blok boyutları daha sonra karşılaştırılabilir. Tam bölünmeyen matris boyutlarında eklenen doldurma alanının gerçek saklama maliyeti ayrıca hesaba katılmalıdır.

Bloklara ayırmanın amacı, yükleme ve hassasiyet kararlarını modelin tamamı yerine daha küçük birimler üzerinde verebilmektir. Bununla birlikte, her küçük bloğu ayrı SSD okumasına dönüştürmek verimsiz olabilir. Mantıksal blok ile fiziksel I/O paketi aynı büyüklükte olmak zorunda değildir; komşu blokların daha büyük paketlerde birleştirilmesi araştırılmalıdır.

### 3.2. Temel temsil ve artık-hata katmanları

Önerilen başlangıç temsili, dört sıralı 2-bit katkıdan oluşur: `2 + 2 + 2 + 2`.

Bir `W` matrisi için kavramsal süreç şöyledir:

1. İlk katkı, ağırlıkların düşük bitli bir temel yaklaşımını oluşturur.
2. Bu yaklaşımın gerçek çözümlenmiş değeri özgün ağırlıklardan çıkarılır.
3. Kalan artık hata, ikinci düşük bitli katkıyla temsil edilir.
4. Aynı işlem sonraki katkılar için tekrarlanır.

Matematiksel olarak `R₀ = W`, `Qₛ = Decode(Encode₂(Rₛ₋₁))` ve `Rₛ = Rₛ₋₁ − Qₛ` yazılabilir. İlk `k` katkıyla kullanılacak yaklaşım `Ŵₖ = Q₁ + … + Qₖ` olur. Buradaki kodlama yöntemi ve ölçek araması araştırma tasarımının parçasıdır; ikinci dereceden optimizasyonun gerçekleştirilmiş olduğu varsayılmaz.

| Kullanılan katkılar | Nominal kod hassasiyeti | Önerilen anlamı |
| --- | --- | --- |
| Temel katkı | 2 bit | En düşük kaynakla yürütülebilecek yaklaşım |
| Temel + bir artık katkı | 4 bit | Ek ayrıntı içeren ilk genişleme |
| Temel + iki artık katkı | 6 bit | Daha fazla artık-hata düzeltmesi |
| Temel + üç artık katkı | 8 bit | Bu başlangıç temsilinin tüm katkıları |

Bu sayılar yalnız **kod bitlerini** anlatır. Ölçekler, metadata, hizalama ve doldurma maliyetleri dahil değildir. Örneğin grup başına her katkı için bir FP16 ölçek kullanılırsa, doldurulmuş ağırlık başına yaklaşık yük `k × (2 + 16/g)` bit olur; `g` grup büyüklüğüdür. Asıl raporlanacak ölçü, özgün ağırlık sayısına bölünmüş toplam serileştirilmiş bayt olmalıdır.

Ayrıca iki 2-bit artık katkısının toplamı, standart bir statik 4-bit kuantizörle aynı kod kitabı veya aynı kalite anlamına gelmez. Karşılaştırma yalnız adındaki “4 bit” ifadesine göre değil, gerçek bayt ve kalite bütçesine göre yapılmalıdır.

### 3.3. Prefix bağımlılığı ve güvenli geri dönüş

*Prefix*, temel katkıdan başlayan kesintisiz katkı dizisidir. Örneğin ilk ve üçüncü katkının kullanılıp ikincinin atlanması geçerli bir prefix değildir.

Önerilen yürütme sözleşmesi şunları kapsar:

- Temel katkı geçerli ve erişilebilir olmalıdır; bulunamaması veya bozulması açık bir hata sayılmalıdır.
- İsteğe bağlı bir artık katkı zamanında getirilemiyorsa, son tamamlanmış prefix ile devam etme seçeneği bulunmalıdır.
- Bir katkı birden fazla parçadan oluşuyorsa, tüm parçalar tamamlanmadan yeni sonuç yayımlanmamalıdır.
- Kullanılan gerçek prefix çağrı sonucunda görünür olmalıdır; hassasiyet sessizce değiştirilmemelidir.

“Temel katkının yürütülebilir olması”, modelin bütün temel ağırlıklarının kalıcı biçimde VRAM'de tutulması demek değildir. Gerekli temel parçaların sırayla getirilebilmesi için yeterli çalışma alanı bulunmalıdır. Bu koşul da sağlanamıyorsa sistem kontrollü biçimde durmalıdır. Sayısal olarak çıktı üretebilmek ile çıktının dilsel açıdan yeterli olması farklı koşullardır.

Kalite ihtiyacı nedeniyle bir katman için en az iki veya daha fazla katkı zorunlu tutulması da bir tasarım varyantı olarak incelenebilir. Böyle bir minimum prefix seçildiğinde, onun içindeki katkılar artık isteğe bağlı sayılmaz. Geri dönüş yalnız bu minimumu koruyan tamamlanmış prefix'lere yapılabilir; minimum sağlanamıyorsa kontrollü hata gerekir. Bu politika, 2-bit temsilin mekanik olarak yürütülebilmesinden ayrı tanımlanmalıdır.

### 3.4. GPU–RAM–SSD hiyerarşisi

Önerilen veri yolu aşağıdaki gibi düşünülebilir. Bu şema gerçekleştirilmiş bir pipeline veya kanıtlanmış eşzamanlılık sonucu değildir.

```text
SSD: kalıcı temel ve artık-hata paketleri
  │ yalnız ihtiyaç duyulan, doğrulanmış parçalar
  ▼
RAM: tekrar kullanım için sınırlı önbellek
  │ aktarım için sınırlı pinned-RAM tamponu
  ▼
GPU: sınırlı ağırlık önbelleği + çalışma alanı
  │ seçilen geçerli prefix
  ▼
Kuantize katkıları tüketen matris işlemi
```

Bir paket istenince önce GPU önbelleğine, ardından RAM önbelleğine, son olarak SSD'ye bakılması önerilebilir. GPU'da bulunan ağırlık parçası yeniden yüklenmeyebilir. RAM'deki parça SSD okumasını azaltabilir; fakat GPU'da hesaplanacaksa RAM→GPU aktarımı yine gereklidir. Önbelleğe sığmayan parça, paket ve işlem geometrisi buna uygunsa sınırlı bir çalışma tamponu üzerinden akıtılabilir. En az bir geçerli paket ile zorunlu hesap çalışma alanı belleğe sığmalıdır; uygun parçalama da bunu sağlayamıyorsa kontrollü durma gerekir.

İlk tasarımda modelin asıl matris hesabı GPU'da, yerleşim ve aktarım yönetimi CPU'da yürütülebilir. RAM bir saklama katmanıdır; burada tutulması, ağırlığın CPU üzerinde hesaplanması anlamına gelmez. GPU/CPU arasında ortak hesap dağıtımı ayrı bir araştırma kapsamıdır.

Önbellek bütçeleri toplam süreç belleğiyle karıştırılmamalıdır. GPU bağlamı, aktivasyonlar, giriş/çıkış vektörleri, metadata, aktarım tamponları ve KV cache için de yer gerekir. KV cache, önceki tokenların dikkat hesabında yeniden kullanılan anahtar/değer verilerini saklar; ağırlık önbelleğinden farklıdır. İlk kapsamda aktif KV cache'in SSD'ye taşınmaması önerilmektedir.

### 3.5. Uyarlamalı karar mekanizması

Uyarlama iki ayrı karar olarak tasarlanmalıdır:

1. **Yerleşim kararı:** Hangi doğrulanmış paket GPU'da veya RAM'de tutulacak?
2. **Hassasiyet kararı:** Hangi katman veya blok için kaç katkı yürütülecek?

Yalnız önbellek isabetini artıran bir politika, uyarlamalı kuantizasyonu tek başına gerçekleştirmiş sayılmaz. Bir cache miss, zorunlu olarak hassasiyet düşürme nedeni olmamalıdır; aktarım mümkünse talep edilen prefix korunabilir.

Kararlar için kullanılabilecek bilgiler; mevcut bellek bütçesi, paketin bulunduğu katman, yakın gelecekte tekrar kullanım olasılığı, tahmini aktarım maliyeti, katman duyarlılığı ve kalan gecikme süresidir. Çevrimdışı kalibrasyonla her prefix için yaklaşık hata profili çıkarılması; çevrimiçi politikanın bu profili gerçek erişim maliyetleriyle birleştirmesi düşünülebilir.

Önerilen ilk amaç fonksiyonu, seçilen prefix'lerin ağırlıklı hata tahminini, tahmini gecikmeyi ve fiziksel I/O miktarını birlikte azaltabilir. Farklı birimlerdeki terimler normalize edilmeli; katsayılar sonuç görüldükten sonra avantaj sağlayacak şekilde değiştirilmemelidir. GPU/RAM sınırları, temel katkının erişilebilirliği ve prefix bağımlılıkları sert kısıtlar olarak tutulmalıdır.

Başlangıçta basit ve deterministik bir politika tercih edilebilir. Aynı istekler, bütçe ve maliyet girdileri aynı kararları üretmelidir. Öğrenilmiş politika, sürekli bütçe değiştirme veya MoE uzman tahmini ancak basit yaklaşımın sınırları anlaşıldıktan sonra düşünülmelidir.

### 3.6. Dosya biçimi, aktarım ve hesaplama tasarımı

Önerilen altyapıda aşağıdaki bileşenler değerlendirilebilir:

- **Manifest ve indeks:** Matris kimliği, blok konumu, katkı sırası, bağımlılıklar, paket uzunluğu ve dosya konumu.
- **Paket bütünlüğü:** Paket düzeyinde CRC32C ve dosya kimliği için SHA-256 gibi kontroller. Bunlar yetkili yayıncıyı doğrulayan dijital imza yerine geçmez.
- **Hizalama:** Başlangıç adayı olarak 4096 bayt hizalama; gerçek doğrudan I/O gereksinimleri hedef dosya sisteminden doğrulanmalıdır.
- **Linux aktarım yolu:** `io_uring` ve `O_DIRECT` ile sınırlı kuyruk/tampon yönetimi; doğruluk için daha basit bir okuma yolu ile karşılaştırma.
- **GPU aktarımı:** Sınırlı pinned-RAM, yani aktarım için sayfaları sabitlenmiş bellek tamponları; açık sahiplik ve tamamlanma olayları. Bir tampon hem aktarım hem hesaplama bitmeden yeniden kullanılmamalıdır.
- **Hesaplama:** Sıkıştırılmış katkıları tüketen matris–vektör (GEMV) ve matris–matris (GEMM) işlemleri; her çağrıda ikinci bir tam açılmış model kopyası oluşturmaktan kaçınma hedefi.

Asenkron API kullanılması, SSD erişimi ile GPU hesabının gerçekten örtüştüğünü kanıtlamaz. Öngetirme (*prefetch*) ve örtüşme (*overlap*) ayrı deneylerle değerlendirilecek ileri aşama seçenekleridir. Açılışta tüm dosyaların hash için taranması gibi doğrulama kararları da başlangıç gecikmesine dahil edilmelidir.

### 3.7. Dil ve platform tercihi

Araştırma için Python/NumPy ile açık ve denetlenebilir bir matematiksel referans; performans açısından kritik yol için C++17/CUDA düşünülebilir. Python'ın rolü kalibrasyon, doğrulama, deney düzenleme ve politika simülasyonu olabilir; token üretiminin sıcak hesap yolunda bulunması zorunlu değildir.

C veya Rust alternatifleri de değerlendirilebilir. İlk seçimde dilin adı yerine CUDA entegrasyonu, kaynak sahipliği, test edilebilirlik ve geliştirme maliyeti belirleyici olmalıdır. Mac ortamı taşınabilir doğrulama için, NVIDIA/Linux ortamı ise gerçek GPU ve depolama deneyleri için kullanılabilir. Mac CPU/MPS zamanları NVIDIA performansının kanıtı sayılmamalıdır.

## 4. İlgili çalışmalar ve özgünlük sınırı

Aşağıdaki liste 1 Kasım 2026 tarihinde birincil yayın sayfalarından kontrol edilmiş seçilmiş çalışmalardır. Kapsamlı sistematik tarama veya “daha önce hiç yapılmadı” kanıtı değildir.

| Çalışma | Fikirle kesişimi | HARP-Q önerisinin açıklaması gereken fark |
| --- | --- | --- |
| [GPTQ](https://arxiv.org/abs/2210.17323) | Yaklaşık ikinci dereceden bilgiyle eğitim sonrası kuantizasyon | Birden fazla kullanılabilir prefix ile fiziksel yerleşimin birlikte ele alınması |
| [AWQ](https://arxiv.org/abs/2306.00978) | Aktivasyonlara göre önemli ağırlık kanallarını gözetme | Aktivasyon bilgisinin yalnız kodlama değil, kademeli erişim kararındaki rolü |
| [AQLM](https://arxiv.org/abs/2401.06118) | Toplamsal kuantizasyon ve düşük bitli yürütme | Katkıların sıralı erişim, bağımlılık ve geri dönüş sözleşmesi |
| [Any-Precision LLM](https://arxiv.org/abs/2402.10517) | Tek temsilden farklı hassasiyetlerin sunulması | Hassasiyet seçiminin SSD/RAM/GPU maliyetleriyle ilişkilendirilmesi |
| [BitStack](https://arxiv.org/abs/2410.23918) | Artık bloklarının mevcut belleğe göre yüklenmesi | Yalnız kapasiteye göre seçimden öte, fiziksel I/O ve gecikme kararının gerekçesi |
| [MatGPTQ](https://arxiv.org/abs/2602.03537) | İç içe hassasiyetler için PTQ ve özel yürütme kernel'leri | Temsil, katmanlar arası aktarım ve güvenli prefix yürütmesinin özgül birlikteliği |
| [FlexGen](https://arxiv.org/abs/2303.06865) | GPU, CPU ve disk kaynaklarının birlikte planlanması | Gecikme duyarlı kademeli ağırlık erişiminin hangi koşullarda farklı davrandığı |
| [LLM in a Flash](https://arxiv.org/abs/2312.11514) | Flash'tan talebe bağlı ağırlık getirme ve büyük bitişik okumalar | Kademeli hassasiyet paketlerinin fiziksel okuma maliyetine etkisi |
| [M2Cache](https://arxiv.org/abs/2410.14740) | Karma hassasiyet ve HBM/DRAM/SSD önbellekleri | Prefix bağımlılığı, geri dönüş ve maliyet modelinin somut farkı |
| [HOBBIT](https://arxiv.org/abs/2411.01433) | MoE uzmanlarında karma hassasiyetli offloading, öngetirme ve cache | Gelecekte MoE kapsamına geçilirse artık-hata prefix'lerinin getirdiği fark |

Tablonun son sütunu bu çalışmalarda ilgili özelliklerin kesinlikle bulunmadığını iddia etmez; önerinin tam metin incelemesi ve karşılaştırmayla açıklaması gereken ayrışma sorularını gösterir. Özellikle BitStack, M2Cache ve MatGPTQ güçlü yakın çalışmalardır. MatGPTQ'nun 30 Eylül 2026 tarihli v2 sürümü de dikkate alınmalıdır.

Bu nedenle bildirinin katkısı şimdilik “yeni ve üstün bir kuantizasyon algoritması” olarak değil, aşağıdaki bileşenleri bir araya getiren **araştırılabilir bir yürütme tasarımı** olarak kurulmalıdır:

1. Temel ve artık-hata katkıları için açık bir bağımlılık sözleşmesi.
2. Hassasiyet seçimi ile GPU–RAM–SSD yerleşimini birlikte ele alan maliyet modeli.
3. Eksik veya geciken isteğe bağlı katkıda tanımlı geri dönüş davranışı.
4. Kalite, gecikme ve gerçek aktarım baytlarını birlikte inceleyecek değerlendirme planı.

Bunların birleşimi de otomatik olarak özgünlük sağlamaz. Özgün katkı, literatürden somut fark gösterilebilirse savunulmalıdır. Fark yeterince güçlü değilse çalışma, kavramsal sistem tasarımı ve araştırma gündemi olarak daha dar konumlandırılmalıdır.

## 5. Araştırma soruları ve gelecekteki değerlendirme

Bu bölüm uygulanmış deneyleri değil, önerinin ileride nasıl sınanabileceğini tanımlar. ICMUSTED için hazırlanacak kavramsal metinde bu planın bulunması, deneylerin tamamlandığı anlamına gelmez.

| Soru | Önerilen karşılaştırma | İzlenecek ölçüler |
| --- | --- | --- |
| AS1: Artık katkıları hangi kalite–boyut eğrisini sağlar? | Tek tip prefix, katmana göre prefix, uygun statik düşük bitli referans | Gerçek bayt/ağırlık, aktivasyon hatası, perplexity ve görev başarımı |
| AS2: Fiziksel paket büyüklüğü toplam maliyeti nasıl değiştirir? | Küçük paketler ve birleştirilmiş paketler | Okuma sayısı, fiziksel/mantıksal bayt, başlangıç ve çağrı gecikmesi |
| AS3: Cache ve hassasiyet kararını birlikte almak yararlı mı? | Cache yok, basit LRU, yalnız kapasite, önerilen birleşik politika | Eşit kalite ve bütçede gecikme, hit oranı, deadline kaçırma |
| AS4: Güvenli geri dönüş ne zaman çalışmayı korur? | Eksik/geç/bozuk isteğe bağlı paket; zorunlu temel paket hatası | Etkin prefix, çıktı tutarlılığı, kontrollü durma ve yeniden üretilebilirlik |
| AS5: Seçilen prefix GPU'da verimli tüketilebilir mi? | Açıp hesaplama referansı, fused progressive yol, optimize statik W4 | Aynı şekil/batch/hassasiyet koşullarında kernel ve uçtan uca süre |

### 5.1. Deney tasarımı için ilkeler

- Önce küçük matrislerde sayısal doğruluk, ardından gerçek model entegrasyonu değerlendirilmelidir.
- Sıcak tek-matris tekrarı yanında değişen erişim dizileri ve önbelleği aşan çalışma kümeleri kullanılmalıdır.
- Soğuk başlangıç, sıcak yürütme ve önbelleği temizlenmiş yürütme ayrı tanımlanmalıdır. Uygulama cache'ini temizlemek SSD/işletim sistemi önbelleğini otomatik olarak soğutmaz.
- Temsil, ölçek, hizalama ve metadata maliyetleri gerçek bayt hesabına katılmalıdır.
- Farklı yöntemler aynı donanım, model, girdi, bağlam uzunluğu ve bellek koşullarında karşılaştırılmalıdır.
- Kalibrasyon verisi ile kalite ölçüm verisi ayrılmalı; sürümler, seed'ler ve veri kimlikleri kaydedilmelidir.
- Yalnız ortalama verilmemeli; bağımsız tekrarlar ve dağılım raporlanmalıdır. Yeterli örnek olmadan p95/p99 veya istatistiksel anlamlılık iddiası kurulmamalıdır.
- Ölçüm araçlarının ek yükü ayrı incelenmeli; host bekleme süresi saf GPU kernel veya saf DMA süresi olarak adlandırılmamalıdır.
- Başarısız koşullar da rapora dahil edilmelidir. Bellek baskısı altında yavaşlama veya kalite kaybı araştırmanın geçerli sonuçları olabilir.

Gerçek model çalışmasına geçildiğinde ilk token süresi (*TTFT*), tokenlar arası gecikme, token/s, SSD ve H2D bayt/token, toplam RAM/VRAM kullanımı ve model kalitesi birlikte ele alınmalıdır. Operatör düzeyindeki bir kazanç doğrudan token üretim hızına çevrilmemelidir.

### 5.2. İlk kapsam ve sonraki genişlemeler

Önerilen ilk kapsam; tek NVIDIA GPU, Linux, sabit bellek bütçeleri, ağırlık odaklı kuantizasyon ve yoğun modelin sınırlı bir yürütme yoludur. Yoğun model için Mistral-7B sınıfı bir aday ileride seçilebilir; lisans, model sürümü ve indirme koşulları ayrıca doğrulanmalıdır.

MoE, Mixtral-8x7B sınıfı modeller, router-aware öngetirme, çoklu GPU, Windows/Apple üretim backend'leri ve SSD üzerinde aktif KV cache ilk bildiri kapsamına alınmamalıdır. Bunlar kavramsal önerinin gelecek çalışma bölümünde anılabilir. Hiçbir model entegrasyonu veya indirme bu planın yazılmasıyla yapılmış sayılmaz.

## 6. Başlıca riskler ve tasarım yanıtları

| Risk | Önerilen yanıt |
| --- | --- |
| 2-bit temel temsilin kalite açısından yetersiz olması | Temel prefix'i katmana göre genişletme veya farklı kodlama seçeneklerini karşılaştırma; kalite garantisi vermeme |
| SSD erişiminin her tokenı yavaşlatması | Yeniden kullanım, paket birleştirme ve gerekirse daha dar model kapsamı; SSD kapasitesini hızla eş tutmama |
| Cache'in büyük çalışma kümelerinde sürekli boşalıp dolması | Baskı testleri, basit referans politikalar ve kabul/çıkarma kararlarının ayrı incelenmesi |
| Artık katkıların çok sayıda kernel/aktarım başlatması | Fused işlem seçeneğini araştırma; kazancı statik düşük bitli kernel karşısında ölçme |
| Geri dönüş sırasında kısmi katkının çıktıya sızması | Katkı tamamlanmadan sonucu yayımlamama ve hata senaryolarını sözleşmeye dahil etme |
| Düşük cache bütçesine rağmen toplam belleğin yüksek kalması | Çalışma alanı, aktivasyon, KV ve doğrulama kopyalarını ayrıca bütçeleme |
| Sürekli değişen hassasiyetin model davranışını bozması | Katman/token sınırlarını açık tanımlama; doğruluk ve kararlılığı uçtan uca değerlendirme |
| Yakın çalışmalarla özgünlük çakışması | Tam metin karşılaştırması; katkıyı daraltma; “ilk” ve “benzersiz” iddialarından kaçınma |

## 7. ICMUSTED 2026'ya göre yayın stratejisi

### 7.1. Resmî sayfadan doğrulanan koşullar

Aşağıdaki bilgiler 1 Kasım 2026'da [resmî kongre sayfası](https://www.icmusted.com/) ve [tam metin Word şablonu](https://www.icmusted.com/documents/Full_Text_Template_ICMUSTED2026.docx) üzerinden kontrol edilmiştir. Gönderimden hemen önce yeniden kontrol edilmelidir.

| Başlık | İlan edilen bilgi / planımıza etkisi |
| --- | --- |
| Etkinlik | ICMUSTED 2026; 18–21 Aralık 2026; Erzurum; hibrit katılım |
| Konu uyumu | Engineering ve Research & Development and Technological Developments alanları uygun konu başlıkları olarak değerlendirilebilir |
| Yazılı dil | İngilizce; yurt içi katılımcıların sunumu, yazılı metin İngilizce olmak koşuluyla Türkçe olabilir |
| Gönderim | Son tarih 8 Aralık 2026; Word dosyası ve başvuru formu resmî sayfadaki `icmusted@gmail.com` adresine |
| Yayın tercihi | Özet veya tam metin tercihi baştan yapılmalı; yalnız özet gönderenlerden sonradan tam metin kabul edilmiyor |
| Hakemlik | En az iki hakem; başvurudan itibaren iki hafta içinde kabul/ret bildirimi öngörülüyor |
| Kayıt | Son tarih 11 Aralık 2026; ödeme bilgileri kabul sonrası paylaşılacak |
| Program ve kitap | Program 15 Aralık; ISBN'li bildiri kitabı en geç 28 Aralık için planlanıyor; yayın için kabul ve sunum koşulu var |

Kaynak bölümleri: [tarihler](https://www.icmusted.com/#dates), [gönderim](https://www.icmusted.com/#submission), [konular](https://www.icmusted.com/#topics), [kayıt](https://www.icmusted.com/#registration).

**Teyit gerektiren ayrıntılar:** Sayfada 8 Aralık 2026 için “Friday” yazmasına rağmen tarih Salı gününe, 28 Aralık 2026 ise Pazartesi gününe denk gelmektedir. Planda sayısal tarihler esas alınmıştır; sekreterlikten son saat ve zaman dilimi teyit edilmelidir. İki haftalık hakemlik süresi ile 11 Aralık kayıt tarihi, son gün başvurusunda sıkışabilir. Bu nedenle 23 Kasım veya daha erken gönderim hedefi önerilmektedir. Erken kayıt için gösterilen 8 Ekim tarihi bu belge tarihi itibarıyla geçmiştir.

Kongre sayfasındaki ÜAK/akademik teşvik ifadeleri organizatör beyanıdır. Bu belge bunları bağımsız olarak doğrulamaz; ISBN'li kitap, dergi yayını veya belirli bir bilimsel indeks kapsamı ile eş anlamlı değildir. Katılım ücreti, indeks beklentisi ve kurumun değerlendirme koşulları yazar tarafından ayrıca teyit edilmelidir.

### 7.2. Kavramsal bildiri için ilk karar noktası

Kongre açıklaması araştırma, derleme ve devam eden çalışmalara yer verir; fakat **deneysel sonuç içermeyen yöntem önerisinin hangi koşulla kabul edileceği açık değildir**. Tam metin şablonunda standart bir `RESULTS` bölümü bulunur. Bu bölüm uydurma sonuçlarla veya beklenen kazançları gerçekleşmiş gibi gösteren ifadelerle doldurulmamalıdır.

İlk adım, sekreterliğe şu kapsamı teyit ettirmek olmalıdır:

> Çalışma, deneysel sonuç iddiası taşımayan; ilgili çalışmalar, problem formülasyonu, önerilen mimari, yürütme sözleşmesi, araştırma soruları ve gelecekteki değerlendirme protokolünü içeren kavramsal bir yöntem önerisidir. Bu kapsam tam metin araştırma bildirisi olarak uygun mudur? `RESULTS` bölümünün kavramsal tasarım çıktıları veya tartışma olarak düzenlenmesine izin veriliyor mu?

Bu uygunluk teyit edilmeden “kongreye kesin uygundur” veya “kabul edilir” denmemelidir. Uygun bulunmazsa seçenekler; kongreye uygun bir derleme odağına geçmek, gelecekte deneysel bir çalışma hazırlamak veya kavramsal öneri kabul eden başka bir etkinlik değerlendirmektir. Bu seçenekler otomatik kapsam değişikliği değildir; yazarın kararı gerekir.

### 7.3. Önerilen bildiri konumlandırması ve başlık

Önerilen tür: **Kavramsal yöntem/mimari önerisi**. Bu bizim konumlandırma önerimizdir; resmî ayrı bir kongre kategorisi olduğu iddia edilmemektedir.

İngilizce çalışma başlığı:

> **HARP-Q: A Proposed Framework For Hierarchy-Aware Residual Progressive Quantization**

Türkçe açıklayıcı karşılığı:

> **HARP-Q: Bellek Hiyerarşisini Gözeten Artık-Hata Tabanlı Kademeli Kuantizasyon İçin Bir Çerçeve Önerisi**

Ana mesaj, “daha hızlı bir sistem geliştirdik” değil; “kademeli hassasiyet ile bellek katmanları arasındaki erişim kararını ortak bir tasarım problemi olarak ele alan bir çerçeve öneriyoruz” olmalıdır.

### 7.4. İngilizce özet taslağı

Aşağıdaki metin öneri dilindedir; deneysel sonuç veya uygulama başarısı iddiası içermez. Nihai metin, yazar onayı ve kongrenin kavramsal bildiri uygunluk teyidinden sonra şablona aktarılmalıdır.

> Deploying large language models on memory-constrained devices requires decisions about both numerical precision and weight placement. This paper proposes Hierarchy-Aware Residual Progressive Quantization (HARP-Q), a conceptual framework that combines progressive weight representation with demand-driven access across GPU memory, system memory, and solid-state storage. The proposed representation uses an executable base contribution followed by ordered residual contributions, with four successive two-bit stages considered as an initial design. A dependency-aware execution contract would permit only complete precision prefixes and would retain the last completed prefix when an optional refinement is unavailable. The framework distinguishes precision selection from cache placement and proposes using memory budgets, estimated transfer costs, reuse, and calibration-derived distortion profiles to coordinate these decisions. Storage packetization, integrity checks, bounded transfer buffers, and direct consumption of quantized contributions are treated as interacting design choices rather than independent optimizations. The paper also outlines an evaluation methodology covering numerical agreement, serialized storage cost, physical I/O, cache pressure, latency, and model quality under matched resource constraints. No experimental performance or accuracy results are claimed. The intended contribution is a research framework and a set of testable questions for studying the trade-offs between progressive precision and hierarchical weight access. Its effectiveness and distinction from existing quantization and offloading approaches require future empirical validation.

Önerilen beş anahtar kelime: **Progressive quantization; Memory hierarchy; Weight offloading; Large language models; Adaptive inference.**

### 7.5. Tam metin taslağının bölümleri

Hedef uzunluk önerisi 5–7 sayfadır; bu bir kongre üst sınırı değildir. Şablon en az 3 sayfa ister ve üst sınır belirtmez. Bölüm adlarının uyarlanması sekreterlik teyidine bağlıdır.

1. **Introduction:** Bellek problemi, yoğun modelde tekrarlayan erişim, araştırma sorusu ve önerinin sınırı.
2. **Related Work:** Kuantizasyon, progressive/nested temsiller ve offloading/cache çalışmalarının karşılaştırılması. Gerekirse girişin alt bölümü yapılabilir.
3. **Material and Method / Proposed Framework:** Temsil, prefix bağımlılığı, veri yolu, maliyet modeli, bellek sınırları ve hata davranışı.
4. **Conceptual Analysis and Evaluation Plan:** Tasarım kararlarının gerekçeleri, sınanabilir sorular, değerlendirme ölçütleri ve riskler. Şablondaki `Results` başlığının nasıl ele alınacağı yazılı olarak teyit edilmelidir.
5. **Conclusion:** Önerilen çerçevenin amacı ve gelecekte doğrulanması gereken noktalar. Deneysel üstünlük beyanı bulunmamalıdır.
6. **References:** Metin içinde geçiş sırasına göre IEEE biçiminde kaynakça.

Önerilen görseller; bir mimari akış şeması, katkılar arasındaki bağımlılık şeması ve yöntemin yakın çalışmalarla karşılaştırıldığı bir tablodur. Performans grafiği, ölçüm tablosu veya uydurulmuş örnek başarı değerleri kullanılmamalıdır. Şemalar “önerilen tasarım” olarak etiketlenmelidir.

### 7.6. Şablon kontrol listesi

[Resmî tam metin şablonu](https://www.icmusted.com/documents/Full_Text_Template_ICMUSTED2026.docx) şu biçim koşullarını içerir:

- İngilizce metin; en az 3 sayfa; A4 ve dört yönde 2,5 cm kenar boşluğu.
- Gövde Times New Roman 10 punto, tek satır aralığı, iki yana yaslı; paragraf girintisi yok.
- Ana bölüm başlıkları 12 punto; alt başlıklar 10 punto ve kalın.
- Özet tek paragraf ve en fazla 300 kelime; en fazla 5 anahtar kelime.
- Kaynaklar IEEE biçiminde, metindeki ilk geçiş sırasına göre numaralı.
- Şablonun üst/alt bilgi, sayfa numarası ve biçim düzeni korunmalı.
- Şablon denklemler için MathType kullanımını belirtir; farklı bir denklem aracı kullanılacaksa uyumluluk teyit edilmeli.
- Yazar adları, gerçek kurum bilgileri ve sorumlu yazar e-postası doğrulanmalı; kurumsal bağ uydurulmamalı.
- Word dosyasına [Paper Submission Form](https://www.icmusted.com/documents/Paper_Submission_Form_ICMUSTED2026.docx) eklenmeli; güncel form alanları gönderim öncesinde kontrol edilmeli.

Bu `.md` dosyası hazırlık belgesidir; kongrenin istediği nihai Word dosyasının yerine geçmez. Türkçe açıklamalar hazırlık içindir; gönderilecek bildiri İngilizce hazırlanmalıdır.

## 8. Tarihli hazırlık planı

Planın başlangıcı 1 Kasım 2026'dır. Aşağıdaki işler yazım ve araştırma tasarımına yöneliktir; deney yapılmış sayılmaz ve yeni uygulama/benchmark yürütme yetkisi anlamına gelmez.

| Dönem | İş | Tamamlanma ölçütü | Bağımlılık |
| --- | --- | --- | --- |
| 1–3 Kasım | Kavramsal tam metin uygunluğunu, bölüm düzenini ve takvimi teyit etme; yazar/kurum/katılım tercihi | Sekreterlik yanıtı veya açıkça kaydedilmiş belirsizlik; gönderim yolunun kararlaştırılması | Yok |
| 3–8 Kasım | Yakın çalışmaların tam metinlerini inceleme ve katkı sınırını daraltma | Her katkı cümlesinin ilgili çalışmaya karşı gerekçesi; savunulamaz özgünlük iddialarının çıkarılması | Konu kapsamı |
| 8–12 Kasım | Kavramsal yöntemi kesinleştirme | Temsil, bağımlılık, bütçe, veri yolu ve hata davranışının birbiriyle çelişmemesi | Literatür karşılaştırması |
| 12–15 Kasım | Gelecekteki değerlendirme protokolünü yazma | Her araştırma sorusu için kontrol grubu, ölçü ve olumsuz sonuç ihtimali | Yöntem tasarımı |
| 15–19 Kasım | İngilizce tam metin ve özgün şemalar | 5–7 sayfalık hedef taslak; deneysel sonuç iddiası bulunmaması; kaynakların eşleşmesi | Önceki üç içerik işi |
| 19–22 Kasım | Teknik, dil ve biçim incelemesi | Yazar onayı; ≤300 kelimelik özet; doğru kaynakça; resmî Word şablonu ve form | Tam metin; uygunluk teyidi |
| En geç 23 Kasım hedefi | Yazarın onayladığı dosyaları gönderme | Gönderim kopyası ve alındı teyidi saklanması | Nihai onay; bu belge tek başına gönderim izni değildir |
| 24 Kasım–7 Aralık | Hakem/sekreterlik yanıtını izleme ve izin verilen düzeltmeler | İstenen değişikliklere maddeli yanıt; yeni sonuç uydurulmaması | Başvuru |
| En geç 11 Aralık | Kabul sonrası kayıt ve katılım işlemleri | Kabul durumu, ücret ve kayıt koşullarının yazar tarafından doğrulanması | Kabul; ödeme ayrıca yazar onayı gerektirir |
| 12–17 Aralık | Sunum provası ve teknik hazırlık | Süresi organizasyondan teyit edilmiş sunum; öneri/bulgu ayrımının korunması | Program ve sunum biçimi |
| 18–21 Aralık | Kabul edilen bildiriyi sunma | Atanan oturuma uygun katılım | Kabul ve kayıt |
| 28 Aralık civarı | Bildiri kitabı kaydını kontrol etme | Başlık, yazarlar, sayfa ve ISBN kaydının kontrolü; tarihin değişebileceğinin izlenmesi | Organizasyonun yayını |

Resmî son gönderim tarihi 8 Aralık olsa da iç hedef 23 Kasım'dır. Bu daha erken tarih, belirtilen iki haftalık değerlendirme süresine alan bırakmak için önerilir; kabul veya zamanında yanıt garantisi değildir. Uygunluk teyidi olumsuz gelirse bu takvim uygulanmadan kapsam yeniden kararlaştırılmalıdır.

### 8.1. Gönderimden önce üç karar kapısı

**Kapı A — Uygunluk:** Sonuçsuz kavramsal yöntemin kabul edilebilirliği ve `Results` bölümünün düzeni net mi? Net değilse gönderime hazır denmemeli.

**Kapı B — Bilimsel savunulabilirlik:** Okur, bunun hangi problemi ele aldığını, yakın çalışmalardan hangi açıdan ayrışmayı hedeflediğini ve hangi iddiaların sınanmamış olduğunu anlayabiliyor mu?

**Kapı C — Teslim:** Tüm yazarlar metni onayladı mı? Kaynaklar, Word biçimi, form, yayın tercihi ve iletişim bilgileri doğru mu? Bu kapı yalnız belge hazırlığıyla kendiliğinden geçilmiş sayılmaz.

## 9. Bildiride kullanılacak ve kaçınılacak dil

| Kullanılabilecek ifade | Kaçınılacak ifade |
| --- | --- |
| “Bu çalışmada bir çerçeve önerilmektedir.” | “Sistem geliştirilmiş ve başarısı kanıtlanmıştır.” |
| “Bellek kullanımını yönetmeyi amaçlamaktadır.” | “Bellek sorununu ortadan kaldırmaktadır.” |
| “İsteğe bağlı katkılara güvenli geri dönüş tasarlanmaktadır.” | “Her koşulda kesintisiz ve kaliteli çıkarım sağlar.” |
| “Gecikme ve kalite arasındaki ilişki araştırılacaktır.” | “Daha hızlı ve daha kaliteli olduğu gösterilmiştir.” |
| “Özgünlük olasılığı bu ortak tasarımda araştırılmaktadır.” | “Dünyada ilk kez böyle bir yöntem geliştirilmiştir.” |
| “Deneysel doğrulama gelecek çalışma kapsamındadır.” | “Beklenen kazanımlar deneysel sonuç olarak sunulmaktadır.” |

İngilizce metinde `we propose`, `is intended to`, `would`, `could` ve `requires evaluation` kullanılabilir. Deneysel kanıt gerektiren `we achieved`, `outperforms`, `experiments demonstrate` veya `state-of-the-art` ifadeleri bu bildirinin kapsamına uygun değildir.

## 10. Yazarın tamamlaması gereken bilgiler

- Kavramsal tam metin için sekreterlik teyidi.
- Yazar listesi, yazar sırası, gerçek kurum/bağımsız araştırmacı bilgisi ve sorumlu yazar.
- Çevrim içi veya yerinde katılım; Türkçe veya İngilizce sunum tercihi.
- Etik kurul gerekliliği değerlendirmesi: insan/hassas veri içermeyen kavramsal kapsam açıkça belirtilmeli; muafiyet veya izin uydurulmamalı.
- Yapay zekâ destekli yazım/kodlama beyanı konusunda kongrenin ve kurumun güncel politikasının kontrolü; nihai bilimsel sorumluluk yazarlardadır.
- Ücret, yayın kaydı, olası indeks koşulları ve son saat/zaman dilimi teyidi.
- Kaynakların tam metin denetimi ve nihai IEEE kaynakçanın hazırlanması.

Bu belgenin temel tercihi, fikri büyük bir başarı iddiasına dönüştürmek değil; neyin önerildiği, neden araştırılmaya değer olduğu ve hangi koşullarda yanlışlanabileceği açık olan bir bilimsel öneriye dönüştürmektir.
