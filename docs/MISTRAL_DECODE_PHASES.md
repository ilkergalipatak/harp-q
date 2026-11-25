# Mistral W6: bir sonraki token nerede bekliyor?

Bu deney [kompakt RAM pilotundaki](COMPACT_RAM.md) **aynı HARP-Q yürütmesini**
inceler. Yeni bir hızlanma, yeni bir kuantizer veya yeni bir kalite sonucu
değildir. İki ayrı saat kullanıldı:

1. **Uygulamanın beklemesi:** RTX 4090 / Ubuntu'da batch=1, 16 token (8+8
   prefill), dört greedy çıktı, ısınma yok. Her süreçte soğuk özel model
   dosyaları, swap=0, 4 GiB cgroup ve doğrulanan 2.560 MiB MPS istemci tavanı.
   GPU/RAM paket alanları 256/1.280 MiB. Normal derleme ile yalnızca tanılama
   derlemesinde açılan `steady_clock` ölçümleri ayrı süreçlerde çalıştırılır.
   Her geçişte 224 projeksiyonun 11 ayrık bölümünün süreleri ve giriş sayıları
   alınır. Saatlerin toplamı projeksiyon süresine tam eşit olmalı. Dışta kalan
   süre Python, Torch, modelin diğer işlemleri ve uç nokta masraflarını içerir.
2. **GPU cihaz faaliyeti:** normal kitaplığın bağımsız bir Nsight Systems
   koşusunda **yalnız ilk sıcak decode forward** kaydedildi. Bu çalışmada
   aynı ağırlıklar, paket bütçeleri, girdi ve GPU KV kullanıldı fakat toplam
   cgroup/MPS tavanları **uygulanmadı**. İz, gerçek kopya ve kernel sürelerini
   verir; gecikme kıyasına dahil edilmez. Bu süreler CPU saatlerine eklenemez.

Ortam, model revizyonu ve disk: [sınırlandırılmış W6 protokolü](CONSTRAINED_W6.md).
Yeni ağırlık yok. Altı sınırlı çalışma ve ayrı cihaz izi sabit referansla
aynı 19×32.000 FP32 logiti, dört çıktı ID'sini ve paket trafiğini vermeli.
Önceden tanımlı 32×7 projeksiyon sırası, her matristeki sıcak/soğuk
isabetler ve disk/hesap/aktarım bölümlerine kaç kez girildiği hem yürütmede
hem manifestten bağımsız tekrar hesabında denetlenir.

## Uygulama tarafı: sıcak decode

İki temiz çiftin sırası açık/kapalı (A), kapalı/açık (C). Üç ardışık
decode adımının çift içindeki medyanları A: **5,828 / 5,811 s**,
C: **5,838 / 5,868 s** (sırayla). Gözlenen tanılama farkı yaklaşık
%0,28 ve %0,51; genellenebilir araç ek yükü veya hizmet p95'i değildir.
Aradaki B çifti de doğru sonuç verdi, fakat son tanılama tokenının 1,9 s'si
ayrı bir CPU testinin başlamasıyla çakıştı. B'nin iki kolu da gecikme
özetinden çıkarıldı; ham kayıt ve dışlama nedeni denetim dosyasında duruyor.

| Bölge | Temiz iki tanılama koşusundaki altı sıcak adımın medyanı | Neyi içeriyor? |
|---|---:|---|
| SSD isteğini gönder ve bekle | 2.160,7 ms | Direct I/O, completion işleme ve SSD yükünün CRC kontrolü; saf disk servis süresi değil |
| Host doğrulaması | 1.552,6 ms | Geometri/codec, scale çözümü, geçici kopyalar; RAM isabetlerindeki CRC dahil |
| Hesap ve sonluluk sonucunu bekle | 1.194,6 ms | CUDA stream bağımlılıkları, hesap, D2D, durum kontrolü ve senkronizasyon |
| SSD kaynağını hazırla | 505,4 ms | Pack kimlik kontrolü, direct dosya ve io_uring kurulumu |
| GPU aktarımını kuyruğa koy | 134,3 ms | Host çağrısı ve slot işlemleri; fiziksel kopyanın süresi değil |
| Diğer native bölgeler | Ayrı medyanlar | Diğer/temizlik 185,3; cache 48,9; RAM kopyası 22,3; çalışma alanı 6,1; sonlandırma 3,9; stage hazırlığı 1,8 ms |
| Native projeksiyonların dışında | 31,9 ms | Dış token saati eksi 224 native aralık toplamı |

Bağımsız medyanları toplayarak tek tokenın tam süresini çıkarmayın.
Her **tekil** örnekte ise faz toplamı native süreye tam eşittir. Aynı
adımda 25.311 SSD isteği, 8.993 RAM ve 1.024 GPU isabeti var. Linux blok
okuması = native direct read = 4.048.015.360 B/decode; ağırlık H2D
5.294.946.304 B. Altı sınırlı süreç de beklenen GPU tavanı tahsis testinden
geçti ve OOM kill olmadı.

## Cihaz tarafı

Nsight aynı GPU/bağlam/süreçte **34.304 H2D kopyasında 5.294.946.304 B**
buldu; cihazdaki toplam kopya süresi **235,631 ms**. **35.328 paket GEMV**
toplam **398,256 ms**, 35.552 sonluluk denetimi kerneli 59,683 ms.
35.552 adet 4 B durum kopyası dışında D2H yok; aktif KV ve ağırlıklar
D2H yolundan dönmedi. Bu ileri geçişteki diğer Torch kernelleri, D2D,
memset ve durum kopyaları dahil izlenen işlerin zaman aralıklarının birleşimi
**812,480 ms**; ilk faaliyetten son faaliyete **5.995,621 ms**.
Bu oran donanım kullanım sayacı değildir. İze CPU işlerini, profiler'ın
etkisini ve aralarda diğer süreçlerin olası faaliyetlerini eklemedik.

**Karar:** İlk deney olarak aynı matriste ve residual aşamada, aynı pack'ten
peş peşe okurken dosyayı ve io_uring kaynağını tekrar kullanmayı sınamak.
25.311 SSD isteğini veya baytları değiştirmeden tekrarlanan kurulumları
azaltabilecek, sınırları belirli bir değişiklik. Bu faz deneyinde kazanç
ölçülmedi; [sonraki eşleştirilmiş koşuların sonuçları](STAGE_SOURCE_REUSE.md)
ayrı raporlandı.
Her istekte dosya kimliği ve CRC denetimleri, atlanan residual'ın geri alınması,
tek pinned slot, en fazla bir aktif kaynak ve FD temizliği korunmalı.
Gecikme kapısı: aynı kompakt W6 tavanlarında ters sıralı iki çiftte, normal
(tanılamasız) derlemelerle sıcak medyanın her çiftte en az %5 azalması;
aynı 19×32.000 logit ve birebir paket trafiği. Önceki
[ödünç tampon deneyi](SPEC_BORROWED_VALIDATION.md) reddedilmişti; bu çalışma
o doğrulama değişikliğini yeniden açmaz. H2D'yi tek başına hızlandırmanın
veya disk/hesabı tamamen örtüştürmenin getirisi burada ölçülmedi.

## Yeniden çalıştırma

Ubuntu'da deney kökü `/home/ilkergalipatak/harpq-phases.WZyFpd`. Normal
kitaplık ve önceki bağımsız logit/ölçüm özeti `harpq-compact.SwNGQu` altında.
Normal ve tanılama .so dosyaları aynı ABI'nin üretim çağrılarını destekler.
Tanılama için ayrıca CMake'de `-DHARPQ_ENABLE_CACHE_DIAGNOSTICS=ON` gerekir;
OFF kitaplık faz okuma sembollerini içermez. Rapor tam ve sağlıklı nominal
W6 ileri geçişi içindir; bozuk bir paketin eksik çalışmasını hızlanma olarak
skorlamaz. Üretimde bu tanılamayı açmak gerekmez.

```sh
E=/home/ilkergalipatak/harpq-phases.WZyFpd
C=/home/ilkergalipatak/harpq-compact.SwNGQu
B=/home/ilkergalipatak/harpq-budget.Vff0L5
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB="$C/src/build/cuda/native/cuda/libharpq_torch_projection.so"
DIAG="$E/src/build/diag/native/cuda/libharpq_torch_projection.so"
cd "$E/verified"
PYTHONPATH=src "$PY" scripts/audit_model_phases.py --root "$B" --prior "$C/clean-audit.json" \
  --normal "$LIB" --diag "$DIAG" --device "$E/device" --output "$E/replay-new.json"
```

Yeni ölçüm için [geçici sistem servisi ve soğuk dosya prosedürünü](CONSTRAINED_W6.md#tekrar-ve-iz-sürme)
izle: her iki kolda `--compact-ram --host-gib 4 --cache-ram-mib 1280`, sadece
tanılama kolunda `--phases --library "$DIAG"`. Çıktı dizinleri yeni olmalı.
Bağımsız CUDA izinde normal .so ve `scripts/budget_native.py` için mevcut,
boş bir çıktı dizini gerekir. Standart girdisine sabit 16 validation ID'sini
ver; işçi argümanları `"$B/fixtures/full" "$LIB" "$OUT" 256 1280 LAUNCH_NS
--compact-ram --uncapped-decode-trace` (LAUNCH_NS: süreç öncesi monotonic ns).
`nsys profile --trace=cuda --sample=none --cpuctxsw=none
--capture-range=cudaProfilerApi --capture-range-end=stop` kullan. 2022.4.2
kurulumunda gerekirse [QDSTRM dönüştürme tarifini](STREAMED_TINYLLAMA_PILOT.md)
uygula ve SQLite'ı `$OUT/warm.sqlite` olarak dışa aktar.

Kaynak kontrol noktası `907c19f`; denetim JSON SHA-256
`bdebcd634cd8132d024ff76937dcd2c4c0c8af79d22c7a2958895b858a2b666a`.
Temiz Git kopyasından tekrar aynı JSON baytlarını verdi. Temiz kopyada
yeniden derlenen OFF kitaplık eski ölçüm kitaplığıyla **aynı binary hash'ine
sahip değil**. Bu nedenle ayrıca `phaseRelease` koşusu yapıldı: aynı
4 GiB/2.560 MiB sınırları, aynı 19×32.000 logit dosyası, KV, yerleşim ve
5 geçişte aynı paket sayaçları. Bu bir ek doğruluk kontrolüdür, vuruş
süreleri yukarıdaki çiftlere dahil edilmedi.
