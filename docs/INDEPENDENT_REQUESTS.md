# İki bağımsız üretimde ağırlık paketini ortak kullanma

Tek yoğun Mistral isteğinde bir sonraki token, önceki token seçilmeden
hesaplanamaz. Fakat **iki farklı isteğin** sonraki aktivasyonları aynı
anda hazır olabilir. Bu durumda iki satırı aynı native projeksiyondan
geçirmek, model ağırlığını bir kez okuyup iki farklı hesapta kullanır.
Attention satırları birleştirilmez: attention ve KV boyutları
`[istek, baş, konum, kanal]` olarak kalır. Bu yöntem tek isteğin gelecekteki
tokenını tahmin etmez; MoE uzman seçiminin de yerine geçmez.

## Kullanım ve sınırlar

[Çevrimdışı üretim komutunda](PACKET_PREFILL.md#kendi-metninle-çalıştırma)
örneğin `--prompt 'The sky is' --prompt 'The sun is' --cohort-width 2
--stream` kullan. Çıkış olayındaki `request` giriş sırasındaki ID'dir;
son `cohort_done` kaydında her isteğin metni ayrı, paket trafiği tüm
grup için **bir kez** verilir. Seçenek verilmezse eski sıralı arayüz
değişmez. Bu bir çevrimdışı çalışma kipi, istek kabul eden bir sunucu değil.

- Çağrı başına en fazla sekiz istek. Aynı token uzunluğundaki istekler
  birlikte yürütülür; farklı uzunluklar ayrı gruplar olur. Padding,
  prompt birleştirme veya bir isteğin KV geçmişini diğerine verme yoktur.
- Native işlemde en fazla sekiz aktivasyon satırı bulunur. Örneğin iki
  istekle prompt başına dörder konum, decode'da istek başına bir konum.
  Her grubun gerçek EOS seçimi ayrı izlenir. Biten satır bir sonraki
  forward'a girmez; yalnız yaşayan satırların GPU KV'si seçilir.
- Aynı grup geçişindeki satırlar aynı prefix'i kullanır. Bu deneyde W6
  sabittir; [okuma kotası kipi](ALIGNED_READ_LIMIT.md) istenirse sonraki
  geçişlerde farklı bir prefix seçebilir. Farklı prefix isteyen veya farklı
  zamanlarda gelen istekleri birleştiren bir çevrimiçi scheduler yoktur.

## RTX 4090: neyi karşılaştırıyoruz?

**Kontrol:** aynı model/önbellek bir kez açılır, iki prompt ayrı hazırlanır,
sonra her decode turunda önce istek 0, sonra istek 1 çalışır.
**Aday:** aynı iki girdi, aynı sıra, decode için iki satır tek paket geçişi.
İki kolun da KV geçmişleri bağımsızdır. İki yöntemde toplam dört prefill
geçişi vardır: 2×(8+8) veya birlikte 4+4+4+4.

Mistral-7B-v0.1, W6, iki sabit 16-token WikiText girdisi, istek başına
dört gerçek greedy çıktı; GPU KV FP32. Isınma yok. İki ters sıralı çift
tek tek soğuk süreçlerde (tekli A, ortak A, ortak B, tekli B). Gerçek
4 GiB host cgroup, swap kapalı, 2.560 MiB CUDA MPS istemci tavanı;
256/1.280 MiB GPU/RAM paket önbelleği, aşama boyunca direct kaynak
yeniden kullanımı, [tam ölçek tablosu](SCALE_TABLE.md) **her iki kolda da**
açık. Ubuntu 24.04.4, RTX 4090, sürücü 580.178.04, CUDA 12.0.140,
PyTorch 2.7.1+cu126, Samsung 980 PRO/ext4.

Önceden seçilen eşik: iki çiftte de altı sıcak çıktı için hız ≥1,5×;
her çiftte decode disk ve H2D toplamları tam yarı; iki akıştaki tüm
konumlar ayrı yoğun W6 hesabıyla tolerans içinde ve argmax'lar birebir.
Hız saati iki ilk tokenın sonuncusunda başlar, iki dördüncü tokenın
sonuncusunda biter. İlk token gecikmesi ayrıca süreç açılışından itibaren
her kullanıcı için ayrı ölçülür. Altı çıktı bağımsız servis örnekleri değil.

| HARP-Q koşusu | İlk token: istek 0 / 1 (s) | İki istek de tamam (s) | Sıcak toplam çıktı/s |
|---|---:|---:|---:|
| Tekli A | 43,75 / 54,36 | 82,12 | 0,2162 |
| Ortak A | 54,45 / 54,45 | 68,32 | 0,4325 |
| Ortak B | 54,29 / 54,29 | 68,13 | 0,4334 |
| Tekli B | 43,97 / 54,54 | 82,18 | 0,2171 |

Altı sıcak çıktı: tekli kipte **24.288.092.160 B** gerçek disk okuması ve
**31.769.677.824 B** ağırlık H2D; ortak kipte sırasıyla **12.144.046.080 B**
ve **15.884.838.912 B**. Her geçiş hâlâ 224 projeksiyon kullanır; üç geçiş
tasarruf edilir. Her iki isteğin KV'si GPU'da, son konumda toplam 9,5 MiB;
ortak kipte iki isteğe ait olması belleğin bedava olduğu anlamına gelmez.
Torch CUDA tahsis zirvesi tekli/ortak 1.098.604.544 / 1.099.182.592 B.
Deney işçisi doğrulama için her konumun logitini tutar; normal komutun
çıktı için bunu saklaması gerekmez. Süreç cgroup zirvesi ve Torch'un
tahsis sayacı aynı metrik değildir.

**Takas:** Bu iki istek birlikte hazır olduğunda toplam işi daha erken
bitirdik; buna karşılık sırada birinci isteğin ilk tokenını yaklaşık
10–11 s geciktirdik. Tek akış, farklı uzunluktaki eşleşmeyen istekler
veya düzensiz gelişlerle aynı sonuç çıkarılamaz.

Her koşuda iki geçmiş için 19×32.000'er skor ayrı yoğun W6 ileri
geçişleriyle karşılaştırıldı (toplam **1.216.000 logit/koşu**).
38/38 konumun argmax'ı aynı; en büyük mutlak fark 0,00005055'ten
küçük. İki istek sırasıyla `[13,13,13,13]` ve
`[28783,28783,1143,1200]` üretir. Bu sayısal eşdeğerlik özgün modelle
eşit dil kalitesi anlamına gelmez. Eşli hız oranları **2,0003×** ve
**1,9959×**; altı sıcak çıktıdaki blok okuması Linux sürecinden ayrıca
alındı ve native fiziksel isteklerle birebir eşleşti.

## Pratik rakip: iki gerçek Q6_K dizisi

Aynı özgün Mistral checkpoint'inden Q6_K, aynı iki girdi, 4 GiB host
ve 2.560 MiB GPU istemci tavanı. Pinned llama.cpp
`4762ad7316dcdec20016ab5985fb46a27902204d`, 10/33 katman GPU'da,
CPU mmap + 8 iş parçacığı. İki ayrı sequence ID, dizi başına 128
context, aynı konum numaraları kullanılır; iki kolda da tek context
oluşturulur. MPS tanığı ve soğuk model sayfaları doğrulandı. İki yeni dizi
de önceki **tek istekli Q6_K** koşusunun ilk dört kararını aynen verdi.
Bu temsilin tokenlarının W6 ile aynı olması beklenmez.

| Q6_K koşusu | İlk token: istek 0 / 1 (s) | İki istek de tamam (s) | Sıcak toplam çıktı/s | 6 sıcak çıktı için blok okuması (GB) |
|---|---:|---:|---:|---:|
| Tekli A | 4,68 / 5,62 | 7,31 | 3,549 | 0,970 |
| Ortak A | 5,11 / 5,11 | 6,47 | 4,415 | 2,251 |
| Ortak B | 5,22 / 5,22 | 6,53 | 4,576 | 2,015 |
| Tekli B | 4,49 / 5,40 | 7,05 | 3,633 | 0,669 |

Ortak Q6_K bu işte ortak HARP-Q'dan yaklaşık 10× hızlı. Q6_K ortak kipte
kendi tekli kipinden daha çok blok okumuş olsa da iki kip de HARP-Q'dan
daha az okudu. GGUF mmap blok sayacı HARP-Q'nun O_DIRECT istek sayacı
değildir; ikisinde de Linux `/proc/self/io` ile fiilî süreç blok baytları
ölçüldü. Q6_K için ağırlık H2D miktarı ölçülmedi. Çok istekli hesap
HARP-Q'ya özgü bir yenilik ya da rakibe karşı kalite–gecikme üstünlüğü değildir.

## Yeniden çalıştırma

Çalışan özellik `111f17d`, doğrulama kaynakları `f3aa011`. Temiz Git
kopyasından iki rapor ilk JSON'larla bit düzeyinde aynıydı. SHA-256:

- HARP-Q: `ffc094a41b5f3ae5ecf7c480198f9907f5db965e21b8ac91da9c13c01dc3de4e`
- Q6_K: `a02abb870adcbe1bb5589a5ee207a9b744dfe032e884ac3d98067533b2cd821b`

TinyLlama sıfır-cache doğrulamasında W2/W4/W6/W8'in hepsinde iki isteğin
ortak ve ayrı yürütmeleri her konumda eşleşti (FP32 toleransı ve birebir
argmax). W4'te ilk istek mevcut bağımsız yoğun referansa göre en çok
0,00001812 mutlak logit farkı verdi. İstek sırasını ters çevirme, sekiz
satıra kadar birlikte işleme ve üç isteği iki farklı uzunluğa göre
ayırma gerçek GPU'da sınandı. Birinci veya ikinci isteğin ilk tokenını
**yalnız testte** bitiş saydığımızda, sonraki projeksiyonların kaydı
tam olarak kalan satırları gösterdi. Bu deneyin JSON SHA-256'sı
`8f69da47163d4acf2c3ca0d44aff4a42fe95936cba075979d329ba760478505b`.
Tek istekli varsayılan TinyLlama komutu önceki dört tokenı verdi.
Mac ve Ubuntu: 323'er Python testi, smoke ve iki golden geçti. Mac
native'de 11 geçti / 18 açık platform atlaması. CUDA projeksiyon kitaplığı
değişmedi; bu turda tam CUDA CTest yeniden koşturulmadı. Yeni C++ Q6_K
kontrolü Ubuntu'da derlenip dört gerçek koşuda çalıştırıldı.

Ubuntu'da küçük deney çıktıları `harpq-cohort.xvCXSr`, mevcut özel model
fikstürleri ve her servis için ayrı soğuk koşu `harpq-budget.Vff0L5` içinde.
Ham verilerden salt okunur tekrar:

```sh
E=/home/ilkergalipatak/harpq-cohort.xvCXSr
B=/home/ilkergalipatak/harpq-budget.Vff0L5
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA
P=/home/ilkergalipatak/harpq-packetperf.2Ms48h
S=/home/ilkergalipatak/harpq-sustained.5kbMvU
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$E/verified"
PYTHONPATH=src "$PY" scripts/audit_cohort.py --root "$B" --ids "$Q/protocol/ids.npy" \
  --library "$P/table.so" --oracle "$E/oracle" --output "$E/new-native-audit.json"
PYTHONPATH=src "$PY" scripts/audit_cohort_control.py --root "$B" --ids "$Q/protocol/ids.npy" \
  --control "$E/src/build/cohort-control" --prior "$S/clean-audit.json" --output "$E/new-control-audit.json"
```

Yeniden zamanlama için [soğuk özel dosya ve systemd tarifini](CONSTRAINED_W6.md#tekrar-ve-iz-sürme)
kullan; önceki kayıtları değiştirme. `scripts/budget_scope.py` için dört
HARP kolunda `--arm harp --host-gib 4 --cache-ram-mib 1280 --compact-ram
--sources stage`. Ad ve `--cohort-width` sırası: `cohortSingleA/1`,
`cohortJointA/2`, `cohortJointB/2`, `cohortSingleB/1`. Q6_K için aynı
servis limitleri, `--arm q6 --host-gib 4` ve adlar `cohortQsingleA`,
`cohortQjointA`, `cohortQjointB`, `cohortQsingleB`. Bu kaynakta
`llama_prefix_control.cpp` dosyasını aynı önceki tarifle `-DHARPQ_SCOPE`
ve `build/cohort-control` olarak derle. Yoğun referans ayrı bir **sınırsız,
zamanlanmayan** süreçtir: `scripts/replay_cohort.py --scope "$B/cohortJointA"
--full "$B/fixtures/full" --ids "$Q/protocol/ids.npy" --library "$P/table.so"
--out YENI_KLASOR`. Kaynak değişir veya dosya zaten varsa denetimi zorlamadan dur.
TinyLlama için `scripts/check_cohort_isolation.py --tiny
/home/ilkergalipatak/harpq-st.gKCN4t --library "$P/table.so" --output
YENI_RAPOR.json` kullanılır.
