# HARP-Q: kullanılmayan ağırlığı açılışta da okumamak

**Durum:** aşağıdaki deney planı, ölçümler alınmadan önce yazıldı.
Seçimli açılış artık Python ve Linux/CUDA okuyucularında uygulanmıştır.
Varsayılan v2 açılış değişmedi. [Biçim ve güven sınırı: D-049](DECISIONS.md#d-049--authenticate-physical-chunks-on-demand-only-under-an-external-pin).
Sonraki [üç kollu gerçek motor kontrolü](FAST_EAGER_SHA.md), daha hızlı bir
tam taramanın ilk-token farkının büyük kısmını kapattığını gösterir.

[İki bellek bütçeli gerçek Mistral deneyi](REPAIRED_ENVELOPES.md)
başlangıç ve decode darboğazlarını ayırıyor. Mevcut v2 okuyucu metadata ve
bağımlılıkları doğruladıktan sonra açılışta her mevcut pack'i 64 KiB'lık
tamponlarla baştan sona SHA-256'dan geçiriyor. Ağırlıklar GPU'ya topluca
yüklenmiyor fakat W4 çalışırken W6/W8 dosyaları da bir kez okunuyor.
2/4 GiB koşularının tamamında HARP-Q süreç sayacı hazır anında yaklaşık
8,67 GB; açılıştan hazır olana kadar 32,07–32,56 s. Bu sayaç ortak
parametreleri ve diğer süreç okumalarını da kapsar; 32 saniyenin tümünü
hash'e atfetmez. Warm decode ayrı bir problem.

Sabit adayın 22.953.784 B indeksindeki kayıtlar bağımsız geri okundu:
dört dolu pack'in her birinde 11.776 sıralı fiziksel extent her baytı
(padding dahil) boşluksuz ve çakışmasız örtüyor; boot boş. Toplam 47.104
tam paketin SHA-256 değerleri için ham tablo **1.507.328 B**; kimlik,
sürüm ve bağlayıcı metadata bu hesapta yok. Bu sayı başka dosya biçimleri
için genel üst sınır değil.

1. Hazırlıkta eski tam pack SHA'larını doğrula. Sürüm numaralı, güvenilen
   paket makbuzuna bağlanan küçük bir digest tablosu çıkar. Her kayıt
   pack kimliği, ofset, fiziksel uzunluk ve tüm padding'i kapsayan içerikle
   eşleşmeli. İndeks ve tablo birbiri yerine kullanılamamalı. Çalıştırma
   dizinindeki doğrulanmamış bir manifest kendi güven kökü olamaz.
2. Mevcut **eager** v2 ve bozuk mevcut dosyayı açılışta reddetme sözleşmesi
   değişmesin. Ayrı opt-in kip, bildirilmiş boyutları, dosya kimliğini,
   indeks SHA'sını, güvenilen tabloyu ve bağımlılıkları açılışta doğrulasın;
   her *gerçekte okunan* fiziksel paketi GPU/cache'e teslim etmeden kontrol
   etsin. Kullanılmayan isteğe bağlı aşamanın içerik doğrulaması ertelenir;
   bu farklı hata zamanlaması açıkça belgelenmeli. Eksik zorunlu dosya
   açılışta reddedilsin; bozuk veri asla hesap, cache veya tokena dönüşmesin.
3. Sahte/takas edilmiş tablo, yanlış ofset, eksik sayfa, değişmiş padding,
   bozuk base/residual, kısa READV, cache yeniden kullanımı ve dosyanın
   sonradan değişmesi için ayrı testler. Kötü niyetli eşzamanlı yazıcıya
   karşı kanıtlanmayan garanti verilmez. SHA'yı sessizce CRC'ye düşürme.
4. Aynı hazır paket, aday ve eager başlatma; pkt ofseti ve istek listesiyle
   W4 açılışında W6/W8 payload'ının hiç okunmadığını göster. İki 2/4 GiB
   zarfında ters sıralı tekrarlar, aynı GPU KV ve aynı logits. Soğuk TTFT,
   yükleme/açılış ve sıcak decode maliyetini ayrı ver. Ancak her iki tekrarda
   TTFT düşer ve talep üzerine doğrulamanın decode maliyeti açıklanırsa
   uçtan uca kazanım olarak değerlendir. Gelişmeden önce rakibe hız/kalite
   üstünlüğü veya Q1 yayın sonucu iddia edilmez.

## Mistral-7B: ilk token daha erken, sonraki tokenlar daha geç

Ubuntu 24.04.4, Ryzen 7950X, RTX 4090, sürücü 580.178.04, CUDA toolkit
12.0.140, Torch 2.7.1+cu126; Samsung 980 PRO, ext4. Aynı Release
kütüphanesi ve model, 256 MiB GPU + 256/1.280 MiB RAM paket cache'i.
Her süreçte 2.560 MiB doğrulanmış CUDA istemci tavanı, RAM 2/4 GiB,
swap sıfır. Batch 1, 16 girdi (8+8), dört greedy çıktı, ısınma yok.
Her bütçede sıra tam-tarama A, isteğe bağlı A, isteğe bağlı B, tam-tarama B.
Her dosyanın başlangıçta soğuk olduğu doğrulandı; 8/8 geçerli, OOM yok.

| RAM | Açılış | Native oturum A/B (s) | İlk token A/B (s) | Sıcak decode A/B (s/token) |
|---|---|---:|---:|---:|
| 2 GiB | Tam tarama | 30,504 / 30,659 | 40,627 / 40,785 | 2,937 / 2,944 |
| 2 GiB | İsteğe bağlı | 0,472 / 0,472 | 13,138 / 13,103 | 4,171 / 4,155 |
| 4 GiB | Tam tarama | 30,344 / 30,464 | 42,240 / 42,414 | 4,110 / 4,131 |
| 4 GiB | İsteğe bağlı | 0,471 / 0,473 | 15,174 / 15,106 | 5,654 / 5,635 |

İlk token süreç başlatmadan ölçülür; “sıcak” sütunu her koşunun üç
token aralığının medyanıdır. Oturum kurucusu sırasında sürece atfedilen
blok okuması her tam taramada **7.614.697.472 B**, yeni kipte
**24.518.656 B**. Tüm model ilk ileri geçişe hazır olduğunda süreç
sayacı yaklaşık 8,667 GB / 1,077 GB: ortak parametreler hâlâ okunuyor.
Bunlar NAND sayaçları değil. Zamanlama dışındaki C++ sistem çağrısı
izinde açılış sıfır pack baytı okudu; ilk W4 parçanın ayrıca istendiği
örnekte yalnızca `base.pack@0` ve `refine-1.pack@0`, her biri
262.144 B. Bu iki okuma tam bir model ileri geçişi değildir.

Dar zarfta beş geçiş W4, geniş zarfta W4/W6/W6/W6/W6; her geçiş için
SSD/H2D ve cache sayaçları bağımsız paket planıyla eşleşti. İki açılışta
ve iki tekrarda yerel logits dosyaları bütçe başına **bayt bayt aynı**.
19 × 32.000 skorun her konumunda bağımsız yoğun kuantize replay ile
argmax aynı; en büyük mutlak fark 0,00002480 / 0,00003147. Sekiz koşuda
çıktı `[4264,3693,28725,298]`. Yeni bir perplexity ölçümü değil.
Önceki [eşit bellekli GGUF kontrolleri](REPAIRED_ENVELOPES.md) bu yeni
ilk-token ve decode sürelerinden de hızlıydı; bu deneyde yeniden
zamanlanmadılar. İki tekrar, tek kısa istem ve tek GPU'dan uzun
üretim, p95 veya rakibe üstünlük sonucu çıkarılmaz.

**Önemli kontrol:** varsayılan tam tarama taşınabilir PicoSHA2, yeni
Linux paket doğrulaması libcrypto kullanıyor. Tamamlanan GPU deneylerinden
sonra dört ayrı soğuk süreçte, 64 KiB okumalarla aynı pack SHA'larını
OpenSSL 3.0.13 ile de hesapladık: 2 GiB'de 5,429 / 5,452 s, 4 GiB'de
5,188 / 5,184 s. Her seferinde 7.591.690.240 B blok okuması ve doğru
özetler. Bu **yalnız tarama**, bir motor veya ilk-token ölçümü değil.
Dolayısıyla 27 saniyelik ilk-token farkının tamamı yeni fikre atfedilemez.
Bir sonraki dürüst kontrol, aynı hızlandırılmış SHA ile tam taramayı
gerçek motora bağlayıp aynı bellek tavanlarında **üçüncü kol** olarak
ölçmek. Ardından doğrulamayı atlamadan okuma/doğrulama/GPU işlerini
örtüştürmeyi dene; tek istek gecikmesini ve uzun üretimi ayrı ölç.

**TinyLlama-1.1B, bağımsız komut satırı kontrolü.** Aynı GPU'da iki
ayrı oturumda tüm 22 katmandan geçildi. Geçişler W4/W6/W6/W6, her biri
537.788.416 B hizalı okumayla sınırlandı. “The sky is” → “the limit.\n”
(`[278,4046,29889,13]`), “The sun is” → “rising in the east”
(`[20493,297,278,9755]`). GPU'da bağımsız yoğun kuantize replay 8/8
seçimi doğruladı. Asıl FP32 checkpoint ilk istemle aynıydı; ikinci istemde
“shining, the” (`[528,2827,29892,278]`) üretti. Bu fark, akış
uygulamasındaki bir hatayla kuantizasyon kaynaklı çıktı farkının neden
ayrı sınanması gerektiğini gösterir. Yanlış tablo anahtarıyla CLI hiç
token yayımlamadı. TinyLlama için hız ölçüsü raporlanmadı.

## Çalıştırma ve yeniden üretim

Güvenilen yayıncı tek seferlik hazırlıkta tam dosyaları doğrular. Çalışma
dizinine yalnız tabloyu ekler; makbuzdan gelen tablo **özetini ayrı bir
kanaldan** taşır. Her açılışta tabloyu yeniden mühürlemek veya çağıran
tarafta aynı dizinden özet hesaplamak bu deneyin güven modeli değildir.

```bash
# Yeni özel model kopyasında; var olan tabloyu ezmez.
PYTHONPATH=src "$PY" scripts/seal_demand_table.py "$WEIGHTS" "$TRUSTED_MANIFEST_SHA" "$WEIGHTS/demand.sha256"
# Modelin tamamını çalıştırır. Eski, tablo kullanmayan kip için son seçeneği çıkar.
PYTHONPATH=src HF_HUB_OFFLINE=1 "$PY" scripts/generate_packed.py --model tiny \
  --assets "$TINY" --library "$LIB" --prompt 'The sky is' --max-new-tokens 4 \
  --cache-mib 0 256 --compact-ram --aligned-read-budget-bytes 537788416 \
  --eligible-prefixes 2 3 --extent-reads --trusted-demand-sha256 "$TRUSTED_TABLE_SHA"
```

Mistral karşılaştırması için önce [önceki makbuzu](REPAIRED_ENVELOPES.md)
doğrulanmış `fixtures/full` ve `prefix-control` dosyalarını **bağımsız
tek bağlantılı** kopyalar halinde yeni, 0700 izinli bir `harpq-budget.XXXXXX`
dizinine al. Aynı dört pack, aynı ortak parametreler ve tokenlar kullanılır;
yeni model veya corpus indirilmez. Bu paketin manifest SHA-256 değeri
`1b534f55714e551aea3eea335d1ae4b888f0c520bc3f0769f850ef799fd306eb`,
beklenen tablo değeri `5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430`.
Paketli projeksiyonlar GPU'ya topluca yüklenmez. Embedding, son çıktı
katmanı, normlar ve aktif KV bu prototipte GPU'da kalır; açılışta hiç
dosya okunmadığı iddia edilmez.

```bash
# Linux, Release; CUDA=ON, IO_URING=ON, SCALE_TABLE=ON, SM89, G++12.
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
for p in 0 2; do
  strace -qq -yy -e trace=pread64,read,readv,preadv,preadv2,mmap,io_uring_enter \
    -o "$TRACE/sample-$p.strace" "$BUILD/native/harpq_chunked_container_probe" \
    "$B/fixtures/full/weights" --sample "$TRUSTED_TABLE_SHA" "$p"
done
# İzleme ayrı süreçte; zaman koşularına strace ekleme.
PYTHON="$PY" bash scripts/demand_envelope_times.sh "$B" "$Q/inputs/ids.npy" "$LIB"
"$PY" scripts/audit_demand_envelope.py --root "$B" --traces "$TRACE" --library "$LIB" \
  --ids "$Q/inputs/ids.npy" --oracle "$Q/greedy" --out "$TRACE/replayed.json"
```

Gerçek Ubuntu kanıtları: `TRACE=/home/ilkergalipatak/harpq-demand.1x5jS4`,
`B=/home/ilkergalipatak/harpq-budget.rnCWj3`,
`Q=/home/ilkergalipatak/harpq-upper-test.IIZMMv`,
`BUILD=$TRACE/src/build/d`, `LIB=$BUILD/native/cuda/libharpq_torch_projection.so`.
Denetim raporu SHA-256 `7a22432ea34900553e3ca00c69fc9804b2d93dd17cfc9ccab83edb6276e004b4`;
ölçülen kütüphane `46d5e831ce66e282c8817600487597d741afb22d7a5e8b613656396b0fa32db0`.
Tiny kopyası `$TRACE/tiny/prepared`; `scripts/check_tiny_demand.py`
normal CLI'yi çalıştırır. Aynı model için `scripts/replay_tiny_read_limit.py`
bir kez paketli yoğun referansla, bir kez `--original` yerel kaynakla
çalıştırıldı. Raporlar `$TRACE/tiny/{dense,original}.json`.
Tarama kontrolü için aynı çalışma dizininden zaman koşularından ayrı
`systemd-run --user --quiet --wait --pipe --working-directory="$PWD" -p MemoryMax=2G -p MemorySwapMax=0 /usr/bin/env PYTHONPATH=src:scripts "$PY" scripts/measure_demand_scan.py --root "$B" --host 2 --out "$TRACE/fresh-scan-2.json"`.
4 GiB için hem cgroup hem `--host` değişir; sıra 2/4/4/2 idi. Kaynak
testleri: Mac ve Ubuntu'da 374 Python testi, smoke ve iki golden geçti;
Mac'te 12 native geçiş ve 19 açık platform atlaması, Linux'ta 31/31 geçiş.
