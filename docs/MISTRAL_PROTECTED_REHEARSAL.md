# Korunan Mistral paket bütçesi: işçi doğrulaması

**Prova sonrası (G30):** [Yeni 16 belge üzerinde gerçek koşu ve karar](MISTRAL_PROTECTED_FRESH.md). Aşağıdaki sonuçlar eski kalibrasyon paneline aittir.

Bu çalışma [yeni belge deneyinden](MISTRAL_PROTECTED_RATE_PROTOCOL.md) ayrıdır. Eski 32×64 panelin yalnız **ilk 16×64 kalibrasyon konumunda** seçicinin ve hata ölçümünün doğru çalışıp çalışmadığını denetler. Son 16 belgeye yeniden puan verilmez. Kalibrasyon girdilerinde aday/sabit kalite farkı yayımlanmaz, eşikler ayarlanmaz.

1. Eski BF16 katman dosyalarının tamamını SHA-256 ile doğrula; işçiye yalnız ilk 1.024 satırı ver. G03'te mühürlenmiş ortalama enerji, kazanç, sabit maske ve tarifeyi değiştirme.
2. İlk süreçte yalnız çift katmanın taban+orta, tek katmanın taban paketi okunabilir. Her katmanın ödenmiş ürün enerjisinden, geleceğe sadece fit ortalamalarıyla bakarak seçim yap. Enerji ve 1.024 ayrı satın alma maskesini mühürle. Beklenen ham paket erişimleri: aşama sırasıyla **448/224/0**.
3. Ayrı süreç ilk makbuzun SHA'sını doğrulasın. Düşük ürün enerjisi bit düzeyinde tekrarlanmalı. Ancak burada üst paketler açılabilir. Beklenen sayılar **448/448/224**. Her katmanın ilk gate/up şeritlerinin iki uç değerini native GGUF alanlarından bağımsız doğrula. Tüm grup ve konumların yerel hatasını kaydet.
4. Üçüncü süreç her maskeyi bağımsız tek-token referansıyla, aile kotalarını ve ücreti token başına kontrol etsin. Eski 2.048 satırlık GPU matris ürününden 1.024 satırlık çalışmaya geçiş nedeniyle arşivin ilk yarısıyla enerji ve yerel hata eşleşmesi için önceden belirlenen tolerans: `rtol=1e-5, atol=1e-12`; bit eşitliğini ayrıca bildir. Bir doğrulama geçmezse kalite sonucu sayma.

Bu ham ölçüm bankasında tüm olası üst paketleri okuyan süreç yalnız denetçidir. Seçilen 84+133 paketin kodlanmış **marjinal** bütçesi (229.462.016 B/token), süreçte okunan ham dosya baytı, fiziksel NAND baytı ve canlı modelin toplam bayt/token değeri farklıdır. Birini diğerinin ölçümü olarak raporlama. BF16 öğretmen yörüngesi serbest decode değildir.

## RTX 4090 sonucu: ilk deneme ve tek değişkenli tekrar

WSL2, GPU 0, PyTorch 2.7.1+cu126 / CUDA 12.6, TF32 kapalı; her GPU süreci 4 GiB, takassız host cgroup'unda. Model: Mistral-7B-v0.1, 32 katman × 14 gate/up grubu. Girdiler ve satın alma kuralı iki koşuda aynı.

| Arşivdeki ilk 1.024 konuma karşı | 1.024 satırlı ilk hesap | 1.024 gerçek + 1.024 sıfır satırlı hesap |
|---|---:|---:|
| Tolerans dışı düşük ürün enerjisi / 458.752 | 7 | 0; tümü bit eşit |
| Tolerans dışı yerel yüksek–düşük farkının karesi / 458.752 | 7.468 | 0; tümü bit eşit |
| Sonraki karar | İşçi arşiv tekrarını geçmedi | İşçi arşiv tekrarını geçti; aday kalite kararı verilmedi |

Eski deney 2.048 satırlı matris çarpımı kullanıyordu. Aynı geometriye dönmek için yalnız sıfır satır eklendi; başka bir belgenin verisi açılmadı. İlk koşuda en büyük göreli fark enerji için %0,00156, hata için %0,401 oldu. İki koşuda 1.024 satın alma maskesinin dosya SHA'sı da aynı. Bu, bu konumlarda sıralamanın değişmediğini gösterir; başka tokenlar için garanti değildir. Kalibrasyonla aynı geometriyi sonraki **yerel ölçümde** de koruyoruz. Bu dolgu canlı inference reçetesi veya hız sonucu değildir.

Seçici ölçüm bankasından **1.423.966.208 B** (448/224/0), denetçi **1.893.728.256 B** (448/448/224) okudu. İkincisi ilk sürecin düşük enerjisini bit düzeyinde tekrarladı; ayrıca 128 bağımsız native GGUF uç kontrolü geçti. Her maskede tam 84 çift + 133 tek paket; kodlanmış ücret her konumda 229.462.016 B. Bu seçicinin çalıştığı bir *serviste* 1.024 bağımsız isteğin SSD trafiği ölçülmüş değildir.

**Tekrar:** WSL `protected-rate.ssFVOD/qualification.WruHVc` dizininden [kanıt listesini](evidence/mistral-protected-rehearsal.sha256) `sha256sum -c` ile denetle. `old-1` ilk denemenin makbuzlarını ve hata günlüğünü, `geom/run` düzeltilmiş doğrulamayı tutar. Yeni boş bir sonuç dizininde yinelemek için, eski fiziksel banka çalışma ortamında `bash /.../geom/launch_protected_screen.sh <boş-dizin> <normalized-input/fit> rehearsal` kullan. Her aşama bir önceki tamamlanmadan başlayamaz. [Seçim ve denetim kodu](../scripts/run_protected_screen.py).

## 16-belgelik BF16 yakalama ve yeni panele geçiş

[Yakalama aracı](../scripts/capture_protected_panel.py) yeni panel yerine önce eski 16 belgeyi özgün iki BF16 shard'ıyla yeniden çalıştırdı. İlk denemede dosyaların ilk yarısı doğruydu, ama bir değişken hem belge sayısı hem shard boyu için kullanıldığından ikinci yarı da yazılmıştı: beklenen 8.388.608 yerine 16.777.216 B/katman. Denetim durdu; `geom/capture-fit` geçerli makbuz üretmedi. Düzeltilmiş sürümde 32 katman dosyasının her biri tam **8.388.608 B**; SHA'ları arşivin ilgili ilk yarısıyla aynı. `capture2/capture-fit/capture.json` bir **prova makbuzu**; kabul edilmiş yeni panel yerine kullanılamaz.

Yeni deneyi açma sırası:

1. [Kör çekilişi sonlandır](MISTRAL_PROTECTED_RATE_PREFLIGHT.md). Nihai makbuzdaki SHA'yı çekiliş sürecinden al; başarısız/eksik çekilişle devam etme.
2. Aynı GPU 0 çalışma ortamında `capture2`, `draw.t2rlNB/normalized-input`, `draw.t2rlNB` ve `protected-rate.ssFVOD` dizinleri eski Python modül yollarıyla birlikte erişilebilir olmalı. 4 GiB no-swap scope'ta `capture_protected_panel.py <deney-kökü> <yeni-yakalama-dizini> --panel <mühürlü-panel-dizini> --seal-pin <çekiliş-SHA>` çalıştır. Kaynak, tokenizer, dört dışlama makbuzu, karşılaştırma dosyaları, 16 belge sınırı/sırası, kimlikler ve token dizisi özetleri doğrulanır.
3. Fiziksel banka ortamından `bash /.../geom/launch_protected_screen.sh <boş-sonuç-dizini> <normalized-input/fit> fresh <yeni-yakalama-dizini> <yakalama-SHA> <çekiliş-SHA>` çalıştır. Önce seçim, sonra uç nokta ölçümü, son olarak sabit eşiğe göre karar. **Bu üçüncü adım yeni belgelerde henüz çalışmadı.**
