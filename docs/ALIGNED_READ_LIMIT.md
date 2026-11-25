# İleri geçiş başına gerçek ağırlık okuma sınırı

İsteğe bağlı bu kipte kullanıcı, bir üst sınır ve kullanıma izin verdiği
precision prefix'lerini belirtir. Örneğin `--aligned-read-budget-bytes
4294967296 --eligible-prefixes 2 3` ile HARP-Q **yalnız W4 ve W6**
arasında seçim yapar. W2'ye kendiliğinden düşmez. `--prefix` ile beraber
kullanılamaz; seçenek verilmezse eski sabit hassasiyet yolu değişmez.
Her prefix sıralı 2-bit aşamalardan oluşur; W6, base + iki residual'dır.

### Neyi sınırlar?

Bir **tam model ileri geçişinde** v2 ağırlık paketi kaçırmalarına ayrılan
hizalı SSD baytlarını. Bir skalâr decode geçişi bir token üretebilir;
prefill grubunda bir veya daha fazla konum, [ortak istekte](INDEPENDENT_REQUESTS.md)
bir veya daha fazla istek aynı bütçeyi kullanır. Kota istek başına
çarpılmaz. Bir metnin toplam disk okumasını, tam süreç RAM/VRAM'ini,
SSD denetleyicisinin iç okumalarını, açılıştaki SHA taramasını, model
metadatasını, ortak parametreleri, H2D'yi veya zamanı **sınırlamaz**.

1. Native oturum açık indeksin kullanılabilir aşamalarını ve **o anda
   saklanan** temel paketlerin fiziksel boylarını inceler; yeni bir dosya
   açmadan her tam prefix için hizalı maliyet çıkarır. Ayrılmış ama boş
   slot isabet sayılmaz. GPU, sabit RAM ve kompakt RAM gerçek kayıtları
   ayrı sayılır. Varsayım: katalogdaki her matristen bir kez geçilir;
   yalnız sıfır cache ve çakışmayan seçici temel yerleşim desteklenir.
   Genel LRU için böyle bir fiyat verilmez.
2. İzin verilen en yüksek **tam ve sığan** prefix seçilir. Hiçbiri
   sığmıyorsa modelin o forward'ı çalışmaz; o adımdan token yayımlanmaz.
   Önceki adımlarda yayımlanmış tokenlar geri alınmaz.
3. Her SSD kaçırmasında, native kod herhangi bir direct kaynak açmadan
   veya isteği göndermeden hizalı extent'i borç yazar. Kota tahsilata
   yetmezse o extent okunmaz. Kısa/hatalı okumaya kredi iade edilmez.
   İndeks hesabıyla yürütme beklenmedik şekilde ayrışırsa limit aşılmaz;
   guard hatasıyla yarım kalan native oturum tekrar kullanılamaz.
   Normal eksik/bozuk **opsiyonel** aşama davranışı yine geçerli:
   mevcut prefix'e geri dönülür, bu sırada denenen okuma ücretsiz değildir.
4. Sonuçtaki `read_steps` listesi aşama, istek satırları, maliyetler,
   seçilen prefix, ayrılan (`charged`) ve dönen (`completed`) baytlar
   ile fallback olan projeksiyon sayısını verir. Buradaki prefix **hedef**
   hassasiyettir; fallback varsa her matrisin aynı hassasiyeti uyguladığı
   iddia edilmez. Daha çok bit seçimi daha iyi metin garantisi değildir.

### Mistral-7B: aynı okuma kotası, iki gerçek bellek tavanı

RTX 4090 / Ubuntu 24.04.4, sürücü 580.178.04, CUDA toolkit 12.0.140,
PyTorch 2.7.1+cu126, Samsung 980 PRO/ext4, O_DIRECT + io_uring. Soğuk
özel model dosyaları, swap kapalı, 2.560 MiB CUDA MPS istemci limiti.
Sabit tek 16-token WikiText girdisi; 8+8 prefill ve üç decode geçişi,
dört gerçek greedy çıktı. Isınma yok. Her iki kolda seçici GPU base
256 MiB, kompakt RAM, stage kaynağı ve tam FP16 dönüşüm tablosu açık.

| Host cgroup / ağırlık RAM cache'i | İlk geçiş | Sonraki 4 geçiş | Sıcak W6 için gereken B/geçiş |
|---|---:|---:|---:|
| 4 GiB / 1.280 MiB | W4 · 3.795.845.120 B | W6 · 4.048.015.360 B | 4.048.015.360 |
| 2 GiB / 256 MiB | W4 · 3.795.845.120 B | W4 · 3.254.968.320 B | 5.152.890.880 |

Her iki koşulda kota **4.294.967.296 B/geçiş**. Soğuk W6 maliyeti
5.693.767.680 B. 4 GiB kolunda ilk sekiz konum W4, geriye kalan 11
konum W6; ilk W4 KV'si W6'ya dönüştürülmedi. 2 GiB kolunda 19 konum da
W4. Her adımda native tahsilat, native dönen bayt ve Linux blok okuması
aynı; manifestten bağımsız maliyet denetimi aşağıdadır. Tek prompt'ta
iki farklı token dizisi kalite ölçümü veya rekabet üstünlüğü değildir.

### Referans, sınır ve hata kontrolleri

- Tam Mistral referansı ayrı süreçte, KV cache kullanmadan 19 konumu tek
  nedensel geçişte işler. Bir defada bir matris açan yoğun FP32 hesabı
  her konuma yukarıdaki W4/W6 geçmişini uygular. Her kolda 19×32.000 logit
  karşılaştırıldı; maksimum mutlak fark sırasıyla 0,00002289 ve 0,00001622.
  Her iki kolda **19/19 argmax** aynı. Son dört greedy ID büyük RAM kolunda
  `28787, 28784, 1143, 1200`, küçük RAM kolunda `28787, 28740, 1143, 1200`.
  Referans aynı kuantize ağırlıkları kullanır; özgün BF16 model değildir.
- RTX üzerinde 8.192 B'lik ilk pakete 8.191 B izin verildiğinde kaynaktan
  okuma ve direct dosya açma sayısı **sıfır**. 16.383 B verildiğinde
  yalnız ilk paket okundu: native ve Linux 8.192 B, bir kaynak açılışı.
  Kısmen dolu önbellek, RAM/GPU isabetleri, eksik residual ve geç CRC
  hatası da sınandı. Bozuk opsiyonel aşama W4'e döndü, okunan 122.880 B
  tahsil edildi. Tamamen önbellekteki base sıfır okuma kotasında çalıştı.
- TinyLlama, GPU/RAM ağırlık cache'i 0/256 MiB. `The sky is` ve
  `The sun is` istemleri tek tek ve iki bağımsız istekli grupta ilk
  geçişte W4, sonraki üçünde W6 ile **tam 537.788.416 B/geçiş** kullandı.
  Her iki isteğin dört ID'si kendi tekli sonucuyla aynı. Bir bayt eksik
  kota başlangıçta reddedildi; stdout'a token çıkmadı. Sabit prefix ile
  önceki native kütüphane çalıştı, o kütüphaneyle yeni kip açıkça reddedildi.
- 327 Python testi, smoke ve iki golden hem Mac'te hem Ubuntu'da geçti.
  Native: Mac'te 12 geçti, 18 platform testi gerekçeli atlandı;
  Ubuntu Release/CUDA SM89 ve io_uring ile **30/30** geçti.

### TinyLlama: aynı paket referansı ile özgün ağırlıklar aynı soru değil

22 katmanlı tam model, iki ayrı dört-token girdi, greedy üretim. Paket
referansı aynı W4 prefill ve W6 decode geçmişini kullandı; önceki üç
çıktı ID'sini takip eden bağımsız, KV'siz, tam nedensel hesap dört
kararın her birini sınadı. Ayrı süreçte SHA-256 ile doğrulanmış kaynak
checkpoint FP32 olarak GPU'ya yüklendi ve **kendi** greedy yolunu izledi.
Yalnız bu ikinci kontrol özgün ağırlıkların ne seçeceğini ölçer.

| İstem | HARP-Q (4 token) | Yoğun paket referansı | Özgün FP32 (4 token) |
|---|---|---|---|
| `The sky is` | `the limit.` + satır sonu | Aynı 4 ID | Aynı 4 ID |
| `The sun is` | `rising in the east` | Aynı 4 ID | `shining, the` |

İkinci istemde özgün model **ilk tokenda** ayrıştı. Bu, native kernelin
paketleri yanlış uyguladığını göstermiyor; iki referansın farkıdır.
İki istemden bir genel kalite oranı türetilmez. Özgün modelin VRAM'de
yerleşik olması sadece referans koşusuna aittir.

### Tekrar çalıştırma

Mevcut doğrulanmış TinyLlama varlıkları için `TINY`, Python için `PY`
ve yeni native kütüphane için `LIB` ayarlayın. Model veya internet erişimi
gerektiren bir indirme adımı yoktur:

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=src "$PY" scripts/generate_packed.py \
  --model tiny --assets "$TINY" --library "$LIB" --cache-mib 0 256 \
  --compact-ram --reuse-stage-source --aligned-read-budget-bytes 537788416 \
  --eligible-prefixes 2 3 --prompt "The sky is" --max-new-tokens 4 --stream
```

Mistral için [hazırlanmış özel model kopyası ve cgroup düzeni](CONSTRAINED_W6.md)
gerekir. Aşağıdaki örnekte `R`, bu düzeni taşıyan çalışma kökü; `IDS`,
sabit kalite girdisi `protocol/ids.npy`; `OUT`, deney için yeni bir özel
çıktı dizini; `OLD`, limit öncesi doğrulanmış native kütüphane. Çıktı
adları kullanılmamış olmalıdır. Kaynak ve tüm ölçüm dosyaları hazırsa
soğuk model koşularını tekrarlamadan doğrudan `audit_read_limit.py` çalışır.

```sh
run_cap() {
  systemd-run --user --quiet --wait --pipe --working-directory="$PWD" \
    -p MemoryMax="${1}G" -p MemorySwapMax=0 -p RuntimeMaxSec=300s \
    /usr/bin/env PYTHONPATH=src "$PY" scripts/budget_scope.py --host-gib "$1" \
    --arm harp --cache-ram-mib "$2" --name "$3" --root "$R" --library "$LIB" \
    --ids "$IDS" --read-limit-pilot --compact-ram --sources stage
}
run_cap 4 1280 readcap4 && run_cap 2 256 readcap2
export PYTHONPATH=src HF_HUB_OFFLINE=1
"$PY" scripts/replay_read_limit.py --root "$R" --library "$LIB" --ids "$IDS" --out "$OUT/oracle"
"$PY" scripts/audit_read_limit.py --root "$R" --library "$LIB" --ids "$IDS" \
  --oracle "$OUT/oracle" --output "$OUT/audit.json"
"$PY" scripts/check_read_guard.py --library "$LIB" --work "$OUT" --out "$OUT/guard.json"
"$PY" scripts/check_read_cli.py --tiny "$TINY" --library "$LIB" --old "$OLD" --out "$OUT/cli"
"$PY" scripts/replay_tiny_read_limit.py --tiny "$TINY" --library "$LIB" \
  --cli "$OUT/cli/report.json" --out "$OUT/tiny-packed.json"
# ORIGINAL: paketlerin üretildiği yerel, doğrulanmış Hugging Face checkpoint klasörü.
"$PY" scripts/replay_tiny_read_limit.py --tiny "$TINY" --library "$LIB" \
  --cli "$OUT/cli/report.json" --original "$ORIGINAL" --out "$OUT/tiny-original.json"
```

Ubuntu kanıt dizini: `/home/ilkergalipatak/harpq-readcap.gpfBYs`.
Ham sınırlı koşular: `/home/ilkergalipatak/harpq-budget.Vff0L5/{readcap4,readcap2}`.
Native kaynak `063e210`, kullanıcı kipi `727a1ac`, temiz kaynak denetimi
`0e5bd54`. Temiz checkout'ta denetim bayt bayt aynı sonucu verdi:
`0455602e552dfe0945474b634b01a757ffa8062c873c1a83b44a9141f898d4d4`
(SHA-256). Ham logitler ve model paketleri Git'e eklenmedi.
İki ayrı TinyLlama referansını çalıştıran kaynak: `2520ae1`.
Ubuntu'da bu temiz checkout ile alınan `tiny-packed-clean.json` ve
`tiny-original-clean.json` SHA-256 değerleri sırasıyla
`8a5b083a441e4f55555e9b99b5425f62a70e0070f0f7122ec7391a3b99b08fc0`
ve `9e6573d587bf35e5faaa63104f1d1dd083fc8b09374bf0591e374739cbb7ada1`.
