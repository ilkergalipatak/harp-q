# Native birleşik ağırlık okuma deneyi

[Disk replay çalışmasının](EXTENT_REPLAY.md) ardından önceden belirlenen ölçüt:
aynı Release kitaplığı, aynı Mistral-7B W6, 16 prompt + dört greedy token,
8+8 prefill, GPU KV. Özel dosyalar her koşu başında soğuk. 4 GiB host
cgroup/swap=0, CUDA istemcisi 2.560 MiB, GPU/RAM cache 256/1.280 MiB.
Tekli aşama kaynağı A; en fazla 4 paket/1 MiB READV B. AB/BA sırasında
iki ayrı çiftin **her birinde** üç sıcak inter-token gecikmesinin medyanı
en az %5 düşmeli. Önceki doğrulanmış W6 ile tüm logits, SSD ve H2D baytları
eşleşmeli, bozuk/eksik aşama ve bütçe testleri geçmeli. Başlangıçtan ilk
token ayrı raporlanır. Bu aşama üretim varsayılanını değiştirmez.

## Ne değişti?

`--extent-reads` aşama kaynağını tekrar kullanır; yalnız aynı matrisin,
aynı aşamasındaki, aralarında dosya boşluğu veya cache isabeti bulunmayan
en fazla dört paketi bir O_DIRECT `IORING_OP_READV` isteğinde birleştirir.
Hedef baştan ayrılmış dört kayıtlı RAM yuvasıdır. Ek bir birleştirme
kopyası yoktur. Tekli kalmış paket eski okuyucudan geçer. GPU'da hâlâ
tek bir 256 KiB aktarım yuvası vardır; 1 MiB yalnız host tarafındadır.
Sıfır cache veya sabit base yerleşimleri desteklenir; dinamik tahliye
ile gelecekteki isabetleri tahmin etmez. Disk biçimi ve varsayılan aynı.

Bütün grubun fiziksel boyutu kaynak açılmadan/gönderilmeden önce bütçeye
yazılır. Her paketin mantıksal baytları için CRC, her hesap öncesi codec
doğrulaması yapılır. Uyumlu bir kısa tamamlanmada yalnız kalan iovec
aralığı yeniden gönderilir. EOF/hata veya bozuk residual son sağlam aşamaya
döner, zorunlu base hatası oturumu zehirler. Hatalı grubun dönen
baytları da hesaba dahildir. Dosya kimliği arabellekteki sonraki paket
kullanılırken de denetlenir. Canlı KV hiçbir zaman bu okuyucudan geçmez.

## RTX 4090: gerçek üretim

Ubuntu 24.04, 6.11.0-28, Ryzen 7950X, RTX 4090, 580.178.04, CUDA toolkit
12.0, Torch 2.7.1+cu126, SM89 Release/G++12, Samsung 980 PRO 2 TB/ext4.
Mistral-7B-v0.1, batch 1, ısınma yok. İki kipte de ölçek tablosu açık;
tokene ait sürelerde ayrıntılı SQE izleme kapalı. Her koşuda bağımsız
cgroup ve özel MPS istemcisi. İlk token zamanı süreç başlatımından itibaren.

| Sıra | Yol | İlk token (s) | Üç sıcak aralığın medyanı (s/token) |
|---|---|---:|---:|
| 1 | Tekli A | 43,959 | 4,678 |
| 2 | Birleşik A | 42,737 | 4,108 |
| 3 | Birleşik B | 42,817 | 4,124 |
| 4 | Tekli B | 46,228 | 5,612 |

Çiftli düşüş **%12,18 ve %26,52**; ikisi de %5 eşiğinin üzerinde.
Tekli B daha yavaştı; bu iki çiftten evrensel hızlanma veya p95
çıkarılamaz. Dört koşunun tümünde 19×32.000 FP32 skor önceki bağımsız
W6 hesabıyla doğrulanmış native skor dosyasıyla birebir aynı. Bu tek
promptun dört greedy ID'si `[13,13,13,13]`; yeni kalite sonucu değildir.
Sıcak adımda 35.328 paket erişiminden 1.024'ü GPU, 8.993'ü RAM isabeti;
25.311 SSD paketi 6.328 grupta okundu. SSD **4.048.015.360 B**, ağırlık
H2D **5.294.946.304 B** değişmedi. Her iki yol da aynı 4.980.736 B aktif
KV'yi GPU'da tuttu. Disk replay'indeki %24,53 bu ölçümün yerine geçmez.

**Ayrı ofset kontrolü.** 64 konumlu, 8×8 gruplu ve grup başına en fazla
4 GiB okumalı W4→W6 geçişinde süre ölçmek yerine gerçek SQE'ler izlendi.
Her dosya kimliği, başlangıç ofseti, boyut ve READ/READV türü önceki tekli
izden ve SHA-doğrulanmış indeksten bağımsız üretilen aralıklarla eşleşti.
İlk grupta 5.888 istek/3.795.845.120 B, diğer yedi grubun her birinde
6.328 istek/4.048.015.360 B. Her grubun Linux blok okuması = önceden
alınan izin = native sayaç. 64×32.000 skor tekli yolla birebir aynı.
Bir ofseti 4 KiB kaydırıp tüm toplamları koruyan negatif kontrol reddedildi.

**Hata kapsamı.** Gerçek Linux liburing gönderimleri ve CUDA kayıt/tahsisleri
test programında bağımsız olarak sayıldı. Dört prefix, cache isabeti, yok
residual, hatalı CRC, CRC'si geçerli ama bozuk codec, zorunlu base hatası,
hizalı kısadan devam, kısadan sonra EOF, tam limit/eksik limit, ilk
upload'dan sonra dosya mutasyonu ve kaynak ömrü sınandı. Sentetik hata
enjeksiyonundaki baytlar emüle edilen tamamlanma baytlarıdır; gerçek
modelin blok ölçümü ile karıştırılmamalı.

**TinyLlama üretim kontrolü.** Aynı 4090'da, mevcut 1,1B pakette iki
prompt ayrı ayrı ve iki bağımsız istek birlikte çalıştırıldı. W4→W6→W6→W6;
forward başına izin ve gerçekleşen okuma tam 537.788.416 B. “The sky is”
→ `[278,4046,29889,13]` (“the limit.\n”), “The sun is” →
`[20493,297,278,9755]` (“rising in the east”). Her iki akış, paketlerden
bağımsız olarak yeniden hesaplanan **yoğun kuantize referans** ile aynı;
özgün checkpoint kalite testi değil. Soğuk bütçe bir bayt eksik olduğunda
tek token yayımlanmadı. TinyLlama süre karşılaştırması yapılmadı.

## Çalıştırma ve tekrar

Mevcut [çevrimdışı CLI](PACKET_PREFILL.md) komutuna `--extent-reads`
eklenir; aşama kaynağı otomatik kullanılır. Örnek:

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=src
"$PY" scripts/generate_packed.py --model tiny --assets "$TINY" --library "$LIB" \
  --cache-mib 0 256 --compact-ram --extent-reads --prompt 'The sky is' \
  --aligned-read-budget-bytes 537788416 --eligible-prefixes 2 3 --max-new-tokens 4 --stream
```

Kanıt kökü Ubuntu `/home/ilkergalipatak/harpq-native-extent.psIVkZ`
(`E`), native kaynak `e782a90`, CLI ve denetim `45fd069`. Model ve büyük çıktılar Git dışındadır.
Ana koşular `$B/{vecStageA,vecExtentA,vecExtentB,vecStageB}`, izli koşu
`$B/vecCappedTrace`. Burada `B=/home/ilkergalipatak/harpq-budget.Vff0L5`,
`PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python`,
`TINY=/home/ilkergalipatak/harpq-st.gKCN4t`. Eşleştirilmiş tekrar:

```sh
cd "$E/verified"
export PYTHONPATH=src HF_HUB_OFFLINE=1
LIB="$E/measured.so"
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA/protocol/ids.npy
C=/home/ilkergalipatak/harpq-compact.SwNGQu/clean-audit.json
S=/home/ilkergalipatak/harpq-extents.OvDnT0/clean/extent.json
"$PY" scripts/audit_native_extents.py --prior "$C" --ids "$Q" --root "$B" \
  --library "$LIB" --output "$E/replay-pairs-new.json"
TR="$E/src/build/tr/native/cuda/libharpq_torch_projection.so"
"$PY" scripts/check_native_extent_sqe.py --budget "$B" --scalar-audit "$S" \
  --library "$TR" --output "$E/replay-sqe-new.json"
"$PY" scripts/check_native_extent_sqe.py --budget "$B" --scalar-audit "$S" \
  --library "$TR" --negative-control
```

Tekrar zamanlama için [4 GiB cgroup prosedürünü](STAGE_SOURCE_REUSE.md)
`scripts/budget_scope.py --arm harp --host-gib 4 --cache-ram-mib 1280
--compact-ram --sources stage|extent` ile, dört **yeni** çıktı dizininde
uygula. SQE izi için ayrı derlemede `-DHARPQ_TRACE_PACK_SUBMITS=ON` ve
[64 konumlu ölçümün](KV_SHIFT.md) `--kv-shift uniform --sources extent`
seçenekleri kullanılır. İki raporun SHA-256'sı sırasıyla
`c9bad6d1f0824e8c724486e6eb12dd8e50afed31f33337b9004a969ed9995609`
ve `9e99de09708438b47170226615ce667b0f04c783d49114921fbb494ead84639b`.
Tiny kontrolü için `scripts/check_read_cli.py --extents` ve ardından
[yoğun referans tekrarı](ALIGNED_READ_LIMIT.md) kullanılır. CLI raporu
`$E/tiny-cli/report.json`, referans `$E/tiny-dense.json`.
Mac ve Ubuntu'da 338 Python testi, smoke ve iki golden geçti. Ubuntu
CUDA/io_uring derlemesinde 31/31 native test geçti; Mac'te platform
testleri açıkça atlandı.
