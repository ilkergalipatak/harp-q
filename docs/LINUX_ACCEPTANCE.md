# RTX 4090: hangi hedefi gerçekten karşıladık?

2026-11-30. Bu tablo [önceden belirlenmiş eşikleri](BENCHMARK_PROTOCOL.md)
değiştirmez. Ubuntu'da çalışan bir özellik, tek bir şekilde geçen bir test
ve rakibe karşı genel bir kazanım ayrı iddialardır.

| Hedef | Durum | Kararı taşıyan kanıt veya eksik kontrol |
|---|---|---|
| CUDA çıktısı, her 2/4/6/8-bit prefix'te referansa uygun | Test edilen şekillerde doğrulandı | [FP32 eleman bazlı toleranslar](BENCHMARK_PROTOCOL.md), [33/33 Linux native test ve gerçek model kaydı](HANDOFF.md). [TinyLlama](HISTORY_VERIFY32.md) toplam 8/8 üretilen ID'de bağımsız **kuantize** yoğun referansla eşleşti. Bu, özgün modelle aynı dil kalitesi demek değil. |
| Progressive W4 ≥ optimize statik W4 hızının %85'i | Özel yerleşik çekirdek 1/6 koşulda geçti; genel hedef açık | [Yeni RTX karşılaştırması](RESIDENT_W4_WIDE.md): L2'yi aşan 14.336×4.096 matris bankalarında hızlı ggml Q4_0/Q4_1'e göre medyan %99,74; altı sıranın tümü ≥%98,33 (yuvarlanmış). Diğer şekil/yerleşimlerde dört olumsuz, bir saat açısından belirsiz sonuç. Bunlar SSD'den üretim veya GEMM ölçümü değil. [Önceki genel GEMV](RESIDENT_W4.md) hiçbir hücrede geçmemişti. |
| H2D ≥ eşleşen izole aktarım hızının %80'i | Tek-yuvalı W6 yolunda geçti; tüm arka uçlara genellenmez | Aşağıdaki üç eşleşmiş cihaz-kopya oranı %99,17–99,28. 64 MiB tek boyutlu test veya ham PCIe hızı payda olarak kullanılmadı. |
| Doğrudan okuma ≥ eşleşen fio hızının %75'i | Gerçek W6 birleşik okuma izinde geçti; tüm boyutlarda değil | [Mistral-7B, QD1, dört eşleşme](EXTENT_SERVICE.md): gerçek native okuyucu + CRC, aynı dosya/ofsetlerde fio hızının %80,36–108,77'si, medyan %81,12. [Sentetik sıcak QD1](HOST_BASELINE.md): 64 KiB hâlâ %45,9; 256 KiB %75,9; 1 MiB %88,5. Bunlar token/s değil. |
| Fiziksel paket baytı / faydalı paket baytı ≤1,2 | Aşağıdaki 32 gerçek Mistral koşusunda geçti; Marian residual bandında geçmedi | Mistral: 1,0239–1,0259. [Marian'da](MARIAN_BAND_CACHE.md) dosya kaynaklı her bandın 32 KiB kodu için 40 KiB çerçeve okunuyor: **1,25×**. RAM/GPU isabetleri kaçırma sayısını azaltır, dosyadan alınan bandın çerçeve maliyetini değil. Bunlar NAND sayacı veya açılış dahil süreç okuması değildir. Dar kenar şekillerinde de (ör. 129×7) hizalama eşiği aşabilir. |
| İki bütçede kalite–gecikme Pareto kazanımı: dense **ve** eğitilmiş MoE | Gösterilmedi | [4.096 hedefli Mistral-7B çalışmasında](REPAIRED_ENVELOPES.md) 2/4 GiB RAM'de HARP-Q PPL 25,153 / 21,851; Q4_K_M 17,919 ve daha hızlı. [Ayrı kör panelde](BLIND_DENSE.md) de Q4_K_M her iki bütçede hem daha hızlı hem daha doğru (192 hedef). [MoE uzman bütçesi](MOE_EXPERT_BUDGET.md) sentetik bloktadır; eğitilmiş Mixtral veya ikinci GPU sonucu değildir. |

**Daha sonraki gerçek model deneyleri bu son satırı kapatmıyor.**
Mistral'da [yeni kalite politikası](MISTRAL_512_CONFIRM.md) 512 ayrı WikiText
penceresindeki 32.768 hedefte Q4_K_M'ye karşı %1 PPL marjını karşıladı.
Aynı penceredeki tokenlar bağımsız tekrar sayılmadı. [İkinci kaynağın](MISTRAL_SECOND_SOURCE.md)
ayrı 512 penceresinde de aynı aday %1 PPL marjını karşıladı (en yüksek üst
sınır +%0,529); bu bir dış gecikme ölçümü değildir. [Dar bütçeli okuma
kazancı](MISTRAL_SMALL_BANDS.md) iki panelde birden gecikme kazancına
dönüşmedi. Eğitilmiş tam Granite MoE'de [native küçük önbellek](GRANITE_NATIVE_CACHE.md)
384 MiB host / 320 MiB motor sınırında iki isteği hızlandırdı.
[Önceden sabitlenen 16 istemde](GRANITE_WORKLOAD16.md) kuantize referansla
skor ve rota eşleşti. Aynı motorun sıfır-önbellek kontrolüne göre ortalama
decode gecikmesi %24,56, p95 %20,76 azaldı. [İkinci fiziksel bütçede](GRANITE_SECOND_BUDGET.md)
(224/288 MiB) aynı kısa istemlerde düşüş %14,86 ve %12,38; mutlak frekans
ortalaması ise ilk bütçedeki 541,17 yerine 607,53 ms/token.
[Aynı frekans önbelleğini koruyarak okumaları birleştirmek](GRANITE_COALESCED.md),
uzman dosya/H2D baytını ve sonuçları değiştirmeden aynı 16 kısa istemde
ortalama/p95'i dar bütçede %20,35/%20,94, genişte %20,80/%21,17 düşürdü.
Düzeltilmiş okuyucuyla baştan tekrarlanan ve yine iki bütçede de 16/16
istemi hızlandıran ölçümde düşüşler sırasıyla %20,19/%20,40 ve
%19,31/%19,88 oldu. Aynı istemlerin tekrarı, bağımsız yeni metin sayılmaz.
[Farklı 16 istemin 32 konumlu deneyinde](GRANITE_CONTEXT32.md#independent-clock-on-the-corrected-reader)
her iki düzende de aynı uzman baytları okundu ve aynı skorlar üretildi.
16 devam adımında bitişik okumalar dar bütçede ortalama/p95'i
610,87/640,00 → 488,61/509,86 ms, genişte 535,50/581,07 → 439,63/479,14 ms
düşürdü. Her bütçede 16/16 istem hızlandı; bu iki farklı metin kümesi
değil, aynı istemlerin iki bütçedeki ölçümüdür. Aktif KV GPU'da kaldı.
[Q8_0 dış kalite kontrolü](GRANITE_Q8_CONTROL.md) dört koşulun üçünde geçti;
ortak eşdeğerlik eşiği geçilmedi.
Bunları dış sisteme karşı iki eş bütçeli kalite–gecikme sonucu olarak sayma.

### Kısa istek: dosyanın hangi kısmını gerçekten okuduk?

[Gerçek paket çekirdeğinde](PACKET_KERNEL.md#rtx-4090-sonucu) kısa
Mistral isteğinin sıcak token aralıkları iki bütçede de %5 eşiğini geçti.
Bu, **aynı HARP-Q paketleriyle** genel CUDA yoluna karşı ölçümdür;
optimize statik W4 paydasını, kalite hedefini veya MoE kapısını kapatmaz.

[Aynı çıktıda uzun yerleşim karşılaştırması](ROW_CLOCK.md#rtx-4090-sonucu):
Mistral 2 GiB zarfında üç gecikme ölçüsü de %5 eşiğini geçti; 4 GiB'de
geçmedi. İki kol da HARP-Q'dur; bu sonuç yukarıdaki rakip karşısında
kalite–gecikme kabul ölçütünü kapatmaz.

Donanım: RTX 4090 / Samsung 980 PRO / ext4. Tek istek, 16 girdi tokenı,
soğuk dosyalar, ısınma yok. Payda yalnız **SSD'den istenen** paketlerin
faydalı bayt toplamıdır; GPU ve RAM isabetlerini tekrar saymaz.
Paket oranının payı hizalı native okuma; süreç oranının payı ise açılıştan
belirtilen token çıkana kadar Linux'un çalışana yazdığı blok okumasıdır
(`/proc/self/io:read_bytes`). İkincisi açılış doğrulamasını da içerir;
hiçbiri NAND sayacı değildir. Çoklu token doğrulamasında bir geçişin bütün
okumasını grubun **ilk** tokenına yükledik.

| Önceki bağımsız çalışma / politika | Koşu | RAM | Süreç oranı: ilk 4 token | Süreç oranı: son token |
|---|---:|---:|---:|---:|
| [Dört-token deneyi](REPAIRED_ENVELOPES.md), paketi baştan doğrula | 2 | 2 GiB | 1,5540–1,5542 | aynı (4) |
| Aynı açılış | 2 | 4 GiB | 1,4679 | aynı (4) |
| [32-token eşleşmiş deney](AUTH32.md), hızlandırılmış tam doğrulama | 4 | 2 GiB | 1,5540 | 1,1082–1,1083 (32) |
| Aynı deney, istek üzerine doğrulama: seri / yardımcı | 4 + 4 | 2 GiB | 1,0911 | 1,0361 (32) |
| [Sekiz istemlik doğrulama](CONFIRM_EIGHT.md), istek üzerine: seri / çoklu token | 8 + 8 | 2 GiB | 1,0911 | 1,0361–1,0419 (32) |

Eşleşmiş deneyde hızlandırılmış tam doğrulama, süreç oranında ancak **15.
tokendan** itibaren sürekli ≤1,2 kaldı; iki istek-üzerine yol ilk tokendan
itibaren bu sınırdaydı. Açılışa atfedilen okuma yaklaşık 8,67 GB ile
1,08 GB (ondalık). Yani paket biçiminin düşük hizalama maliyeti, kısa
istekte bütün dosyayı önceden taramanın maliyetini ortadan kaldırmıyor.
Bu oran yararlı **üretilen token başına** bayt, gecikme veya üstün kalite
ölçüsü değildir. Tablo 32 ayrı native süreçtir; 32 bağımsız istem değildir
ve yeni kör panelin hiçbir çıktısını kullanmaz.

**Tekrar:** Ubuntu'da kaynak `28abd67`; araç her native ve cgroup kaydını
önceki deneylerin SHA-256'larına bağlar. Yeni çıktı yolu kullanılmalı:

```sh
cd /home/ilkergalipatak/harpq-blind.C4RI7z/read-scope-src
PYTHONPATH=src /home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python scripts/audit_read_scopes.py \
  --upper /home/ilkergalipatak/harpq-upper-test.IIZMMv \
  --paired /home/ilkergalipatak/harpq-response32.1FJege/proof \
  --confirmed /home/ilkergalipatak/harpq-confirm8.CatXKn/proof \
  --envelope-root /home/ilkergalipatak/harpq-budget.RfLvEi \
  --demand-root /home/ilkergalipatak/harpq-budget.Q3WGPJ \
  --out /tmp/harpq-read-scopes-replay.json
```

Özgün çıktı: Ubuntu kör deney dizininde `read-scopes.json`, SHA-256
`eb2cdedc993b2e3c31a2f3d9785b65bc7e652c57fea3be03f2a7ee08c23758d7`.

**Mühendislik kararı:** SSD → pinned RAM → GPU yönünde talep edilen
ağırlıkları yükleme ve GPU'da aktivasyon/KV ile gerçek üretim çalışıyor.
[Fiziksel aktarım alt sınırına](DENSE_LINK_FLOOR.md) göre geniş bütçede
salt kopya hızlandırması yeterli değil: doğru çıktı başına taşınan ağırlık
azalmalı. Dar bütçede kör seri/çoklu-token sonuçlarını ve bağımsız kaliteyi
birlikte değerlendir. Ayrı bir kernel deneyi için optimize W4 paydasını
önce sabitle. Router seçtikten sonra uzman açmayı, henüz seçilmemiş bir
uzmanı doğru öngören prefetch olarak sayma.

### H2D: zamanlama öncesinde sabitlenen izole kontrol

Tüm H2D etkinlikleri için, CPU'daki `cudaMemcpyAsync` girişini cihaz
kopyasının sonuna bağla. Yalnız GPU'da kopyaların üst üste binmemesi,
CPU'nun aynı anda kaç iş gönderdiğini göstermez. İki eski W6 izini
SHA-256 ile bağımsız denetimlerine bağla. Eski paket yolunda tek gönderici,
tek kopya stream'i ve her API girişinde (kendisi dahil) tek bitmemiş
H2D yoksa **izole ölçümü başlatma**. Geniş READV yolunun dört tampon
yuvasını tek yuvalı mikrotest ile eşleşmiş sayma.

Referans manifesti `d59137a9f2fd10fc6998da109501c6245beefc5724f29972910b989615a1acae`:
224 matrisin üçer aşamasından, GPU'da kalan en büyük 1.024 taban paketini
çıkarınca boyut/adet: 139.284 B × 29.184, 226.324 B × 3.072,
261.140 B × 2.048. İzole kontrol **ölçülen sırasıyla** aynı 34.304 aktarımı
yapar. Önce üç boyutta tam bayt ve tampon sonu doğrulaması (boyut başına
bir ısınma); sonra üç ayrı süreçte 256 KiB kayıtlı host yuvası → tek
cihaz yuvası. Arada kernel, SSD veya başka GPU istemcisi yoktur. İzler
aynı CUPTI uç noktalarını kullanır; zamanları CUDA event veya host duvar
saatiyle karıştırma. Tekrarlardan yalnız en iyisini seçme: aynı toplam
baytta üç izole sürenin **her biri** gerçek kopya süresinin en az %80'i
olmalı. Bir girişin cihazda başlamasını bekleme süresi bu orana dahil değil.
Saatler kilitli değil ve özgün iz farklı bir oturumdan: olumlu sonuç dahi
yalnız bu tarihsel tek-yuvalı yolun cihaz-kopya oranı içindir; yeni
kısıtlandırılmış modelin veya uygulama uçtan uca hızının kabulü değildir.

```sh
PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python \
  bash scripts/profile_serial_h2d.sh /home/ilkergalipatak/harpq-phases.WZyFpd \
  /home/ilkergalipatak/harpq-extent-phases.38wWSb YENI_MUTLAK_DIZIN
```

**Ölçülen sonuç.** İki arşiv izinde de bir host göndericisi, tek H2D
stream'i ve **her birinde tek bitmemiş H2D** görüldü. Boyut/adetler ve
34.304 aktarımın sırası aynıydı. Önceden seçilen tek-yuvalı paket yolunda
5.294.946.304 B / 235,631 ms = **22,471 GB/s** cihaz-kopya hızı. Üç
bağımsız izole tekrarda eylem süreleri 233,813 / 233,941 / 233,679 ms;
çalışan yolun izole hıza oranları **%99,23 / %99,28 / %99,17**. Üçü de
%80'i geçti. Kaynak `85e5ff2`; Ubuntu, SM89, sürücü 580.178.04. Ön/son
örneklerde PCIe Gen1→Gen4 ×16 (ilk tekrar), sonra Gen4 ×16; 46–47 °C,
saatler kilitli değil. İzole hızı ayrı oturumdaki çalışma kaydıyla kıyaslıyoruz.
İstek başı disk beklemesi, kopyalar arası boşluk veya toplam token süresi
bu oranla açıklanmaz. Dört-yuvalı extent yolunda **261,753 ms** gözlendi;
onun için tek-yuvalı kontrolü eşleşmiş payda olarak kullanmadık.

Ubuntu denetimleri: `h2d-geometry.json`
`91d4e38a7f54234f5028ad6f39f647829aaac17ab6333a1dfaa7ed38a2c8566a`;
`serial-h2d/result.json` `c84df7e20058d0042dfb8409824c1298779a329146cb4c34dc886aa841dee4ad`.
Bu kaynak kopyasında 438 Ubuntu Python testi geçti.
