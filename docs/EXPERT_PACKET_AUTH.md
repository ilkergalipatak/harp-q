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
azalma. Normal/talep sırası AB, BA, BA, AB. Üçüncü çağrıda ikinci girdiyi
aynen tekrarla: açma, SSD ve ağırlık H2D sıfır ve 1.728
GPU isabeti olmalı. Bu kontrolü birincil toplamın dışında tut. Hız kapısı
geçilmezse genel varsayılanı değiştirme; açılış I/O bulgusunu ayrı kaydet.

## RTX 4090: hangi dosyalar gerçekten okundu?

Sekiz uzmandan yalnız 5, 6 ve 0 açıldı. Her iki süreçte de önce 65 özel
dosyanın 374.953 sayfasının soğuk olduğu `mincore` ile denetlendi; sonraki
açma ve okumalar ayrı izlendi. Beş seçilmemiş uzman dizinine hiçbir erişim
gözlenmedi. İki W6 çağrısında **aynı 2.592 doğrudan okuma**, aynı dosya,
ofset, uzunluk ve sırayla tamamlandı. Seçilen her uzmanda dördüncü aşama
fiziksel olarak bulunuyordu. Aşağıdaki birim ondalık bayttır.

| İki çağrı toplamı | Açılışta tüm pack'leri doğrula | Yalnız okunan paketi doğrula |
|---|---:|---:|
| Senkron pack okuma adedi / baytı | 8.760 / 574.095.360 | 0 / 0 |
| Bunun içindeki kullanılmayan W8 baytı | 143.523.840 | 0 |
| Senkron SHA tablosu baytı | 0 | 110.724 |
| Hesap için hizalı doğrudan ağırlık okuması | 430.571.520 | 430.571.520 |
| RAM'den GPU'ya mantıksal ağırlık baytı | 421.186.176 | 421.186.176 |
| Çağrılarda sürece yüklenen Linux blok okuması | 1.006.374.912 | 432.402.432 |

İki kolda da ilk çağrıdaki 1.728 paket isteğinde GPU isabeti yoktu; ikinci
çağrının 864 isteği GPU'dan geldi. İki çıktı dosyası da daha önce bağımsız
yoğun W6 hesabıyla denetlenmiş dosyalarla bit düzeyinde aynı. Ayrı kopyalarda
yanlış kaynak özeti ve eksik base sonuç üretmedi; ilk residual eksikken W8
isteği sağlam W2'yi verdi; yalnız W8 dolgusu bozukken W6 çalıştı ve W8
isteği sağlam W6'ya düştü. Süreç blok sayacı NAND baytı değildir; metadata
ve readahead dahil olabildiğinden paket sayacına **eklenmez**.

Tam yola ayrı entegrasyon testi: `run_mixtral_block.py stream --opening
demand-stage --protect-current` ve güvenilen dokuz-grup katalog özetiyle,
**küçültülmüş sentetik** decoder'ın W2/W4/W6/W8 hidden, router, top-2,
K ve V dosyaları önceki doğrulanmış stage yoluyla **20/20** birebir aynı.
Bu, eğitilmiş Mixtral'den token üretimi değildir. Tam boy uzman deneyinde
gerçek olan FFN ağırlıkları ve transferlerdir; router girdileri kontrol edilir.

**Tekrar ve kanıt.** Ubuntu 24.04.4/ext4, Samsung 980 PRO, RTX 4090,
sürücü 580.178.04, CUDA 12.0.140, G++ 12, SM89, PyTorch 2.7.1+cu126,
batch=1, FP32. Özel kök: `/home/ilkergalipatak/harpq-expert-packet-auth.a5Vzzl`.
Native kaynak `d0c0562`, iz kodu `bdce4d1`, izsiz deney `eb14eb2`.
Normal Release derlemede CUDA ve io_uring açık olmalı. Yalnız izli kitaplığa
`-DHARPQ_TRACE_PACK_SUBMITS=ON`; izsiz zaman koluna yalnız
`-DHARPQ_FAST_EAGER_SHA=ON` ekle. Yeni deney çıktıları boş dizinlere
yazılır; önceki paketleri, makbuzları veya kaynak ağırlıkları değiştirme.

1. Orijinal [tam boy paketlerin](LAZY_EXPERT_PACKS.md) bağımsız kopyasında
   `scripts/expert_packet_auth.py prepare PACKAGES SEAL` çalıştır. Mühür
   SHA-256: `7f214b5809e71f6c358719fe6eed951f43a63c1d178d9aa2dea8636610a644ee`.
2. Aynı aracın `worker` kipini her kol için ayrı süreçte çalıştır;
   `strace -f -qq -yy -s 0 --status=successful -e trace=openat,pread64,read,readv,preadv,preadv2,mmap`
   çıktısı `run/{arm}.strace`, worker stderr'i `run/{arm}.direct`.
   Model config'i ve [önceki yoğun kontrolden geçen iki vektör](MIXTRAL_CENSORED_TRACE.md)
   iki kola aynı verilir. `negative`, ardından `audit` çalıştır.
   `run/audit.json`: `b0675243134f421349476c4b79257952d55a2c4d5f6359ebdbac6b8d1e7d4e4d`.
3. Tam sentetik blok için [önceki mühürlü paketi](MOE_DEMAND_OPEN.md)
   yeniden kullan: katalog `9db65bdf28b58f1503a1ba55c784d622ac1e8499f4343f70bb5b9144097a3df7`,
   `miniature/report.json`: `d590b056289f612b8d7c49d3b9539df36adcde4303b7616d10f1eb7ca054590f`.

## İzleme kapalıyken: zaman nerede kazanıldı?

Sekiz ayrı süreçte 24 çıktı, iki sabit referans vektörüyle birebir eşleşti.
Aşağıdaki değerler dört ölçümün medyanı, milisaniye. İlk iki çağrının
toplamı, *aynı süreçteki* iki sürenin toplamından alınır; satır medyanlarının
toplanmasıyla hesaplanmaz. Yeni uzman açma sayıları iki kolda da aynıdır.

| W6 uzman çağrısı | Hızlı tam SHA | Paket SHA |
|---|---:|---:|
| İki yeni uzman: 5 ve 6 | 735,02 | 611,22 |
| Bir yeni uzman: 0; 5 GPU'da | 312,76 | 251,35 |
| İlk ikisinin toplamı (birincil) | 1.047,77 | 862,92 |
| Aynı 0 ve 5 hazır: yeni açılış yok (kontrol) | 62,32 | 62,34 |

Birincil süre dört eşte sırasıyla **%17,55 / %17,73 / %17,56 / %17,92**
azaldı; önceden belirlenen kapı geçti. Tüm paketler GPU'da kaldığında ise
sekiz koşuda 1.728/1.728 isabet, sıfır SSD ağırlık okuması, sıfır ağırlık
H2D oldu ve süre farkı çiftler arasında −%0,15 ile +%0,32 arasındaydı.
Bu bir uzman çağrısı ölçümü: **tam modelin token/s, TTFT, dil kalitesi veya
llama.cpp karşısında hız kazanımı değildir**. Erişimde paket doğrulaması,
işe yaramayan açılış taramasını önler; her gerçek okumada hash hesaplamanın
maliyeti ve çağrıdaki zorunlu paketler kalır. Varsayılanı değiştirmiyoruz.

Ubuntu kernel 6.11.0-28-generic, OpenSSL 3.0.13; iz ve saat dosyaları ayrı.
Orijinal deney kökünden yeniden üretim (yeni çıktı dizini gerekir):

```bash
R=/home/ilkergalipatak/harpq-expert-packet-auth.a5Vzzl
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$R/timing-src"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" scripts/expert_packet_auth.py clocks "$R/packages" "$R/repeat-clock" \
  --proof "$R/run" --meta /home/ilkergalipatak/harpq-signal.UUfSZJ/mixtral-metadata \
  --gold /home/ilkergalipatak/harpq-guard-clock.StmrdF/times/clock-audit.json \
  --seal "$R/seal.json" --pin 7f214b5809e71f6c358719fe6eed951f43a63c1d178d9aa2dea8636610a644ee \
  --lib "$R/bridge/build/fast/native/cuda/libharpq_torch_projection.so" \
  --lib-pin 627a6f82342d47d8a79c57533f7432bea17bc8724f495fcb710beb12146b6ec4
```

Ölçülen `times/clock.json`: `ce519ce15db66947584d43df016bd1a63cfbe0d76236ca5b204e1832709caec2`.
Tekrarda özet değil, aynı sayısal/I/O koşulları ve bağımsız süreler beklenir.
