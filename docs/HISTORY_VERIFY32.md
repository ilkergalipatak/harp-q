# Aynı SSD okumasından birden fazla doğrulanmış token

Modelin tamamını GPU'ya yüklemeden bir cevabı daha az disk okumasıyla bitirebilir
miyiz? Burada ikinci bir model yok. İstemin ve **o ana kadar yayımlanan** metnin
son 2–4 tokenı daha önce de geçtiyse, önceki eşleşmeden sonraki en çok üç token
taslak olarak alınır. GPU asıl Mistral-7B hedefiyle son gerçek tokenı ve bu
taslağı nedensel sırada, aynı ağırlık paketini kullanarak değerlendirir. İlk
uyuşmazlıkta hedefin kararı yayımlanır; taslağın geriye kalanı yayımlanmaz.
Eşleşme yoksa olağan tek-token hesaplaması yapılır. Yöntem **kuantizeri veya
model kalitesini düzeltmez**; sabit kuantize hedefin kararlarını korumayı amaçlar.

“CD'yi sırası geldiğinde takma” benzetmesi burada 32 katmanın 224 attention ve
MLP projeksiyonuna karşılık geliyor. Sıradaki projeksiyonun gereken hassasiyet
paketleri önbellekte yoksa SSD'den sabitlenmiş RAM üzerinden GPU'ya gelir.
Embedding, son çıkış matrisi ve normlar gibi ortak parametreler GPU'da kalır.
Bu yoğun (dense) modelde her geçiş yine bütün katmanları çalıştırır. Kazanç,
doğrulanabilen birden çok token için bu geçişi yalnız bir kez yapmaktır.
Bu deneyde yeni bir taslak üretme algoritması iddia etmiyoruz: ölçülen şey
mevcut geçmişe bakarak teklif vermenin, doğrulanmış SSD paketlerinin yeniden
okunması ve RAM→GPU aktarımı üzerindeki etkisi.

KV önbelleği GPU'da kalır. Bir gruptan önce etkin KV uzunluğu L ise ve k token
yayımlanacaksa, deneme önbelleği yayımdan önce L+k konumuna kısaltılır. Son
yayımlanan token bir sonraki ileri geçişin girdisidir. Erken EOS'tan sonra
bonus token yoktur. Bu bir mantıksal kesmedir: kesilmiş bir GPU görünümü, eski
tahsisinin son baytlarını hemen serbest bırakmak zorunda değildir. GPU tahsis
zirvesi, etkin KV ve disk/PCIe ağırlık trafiği bu yüzden ayrı ölçülür.

## Sabit mekanizma testi

[Ölçüm öncesi kapı](GGUF_RESPONSE32.md).
Mevcut iki WikiText-2 geçmişi, satır 7 ve 31. Her istem için seri A, aday A,
aday B, seri B. Yardımcılı talep doğrulaması her iki yolda aynı; her koşu soğuk,
ısınmasız, ayrı süreç ve model istemcisi. 16 girdi (8+8), tek istek,
EOS/en çok 32 çıktı. Ubuntu 24.04.4, Ryzen 9 7950X, RTX 4090, sürücü
580.178.04, CUDA toolkit 12.0.140, Torch 2.7.1+cu126, Samsung 980 PRO/ext4.
2 GiB sistem belleği ve sıfır swap, 2.560 MiB GPU istemci sınırı, RAM ve GPU
ağırlık önbelleğinin her biri 256 MiB, 1 MiB sabitlenmiş aktarım alanı.
4 GiB hizalı ağırlık okuma bütçesi W4 ve W6 arasından her geçişte seçim yapar.
Deneyin geçerli olması için her seçim W4 olmalı ve hiç hassasiyet düşüşü olmamalı.

Başarı ölçütü: her çıktının ve tüm 32.000 skorun seri W4 ve bağımsız paketli
yoğun referansla uyumu (tüm konumların argmax'ı aynı; atol=rtol=0,002).
Manifestten türetilen ağırlık baytları her geçişte doğrulanır. Row 31'de her iki
eşlemede de başlangıçtan son tokena kadar en az %5 azalma; row 7'de en fazla %5
gerileme. Grup halinde çıkan tokenların arasındaki çok kısa yayım aralığı
tek-token hesaplama gecikmesi olarak yorumlanmaz. Hizalı uygulama okumaları
ve sürecin Linux blok-okuma baytları, SSD denetleyicisinin NAND trafiği değildir.

### Ölçülen sekiz koşu

| İstem | Sıra | Seri bitiş (s) | Aday bitiş (s) | Decode geçişi | Önerilen / kabul | Bitişte azalma |
|---|---|---:|---:|---:|---:|---:|
| 7 | seri → aday | 119,208 | 118,540 | 31 → 31 | 1 / 0 | %0,56 |
| 7 | aday → seri | 119,290 | 118,983 | 31 → 31 | 1 / 0 | %0,26 |
| 31 | seri → aday | 118,848 | 91,616 | 31 → 23 | 11 / 8 | %22,91 |
| 31 | aday → seri | 119,372 | 91,621 | 31 → 23 | 11 / 8 | %23,25 |

Sekiz koşuda da 32 çıktı geldi; ilk token 11,58–11,66 s. Satır 7'de bayt
tasarrufu yoktur, küçük zaman farkı hız kazanımı olarak sayılmaz. Satır 31'de
iki tekrarda da, prompt dahil hizalı ağırlık okumaları **107.954.831.360 →
81.915.084.800 B**, H2D **113.814.745.088 → 86.288.117.760 B**. Linux sürecinin
ileri geçişlerdeki blok-okuma toplamları burada hizalı okumalarla bire bir
eşleşti. Hizalı/mantıksal oran ~1,026. Cgroup zirvesi 2 GiB, OOM yok; PyTorch
GPU tahsis zirvesi 1.107.550.208–1.107.934.208 B (tüm GPU belleği değildir).
KV'nin son etkin uzunluğu 47 konum.

Her koşuda 47 × 32.000 skorun tamamı bağımsız W4 referansıyla tolerans içinde;
47/47 argmax, 32/32 çıktı aynı. En büyük mutlak fark bağımsız referansa göre
0,000302'den küçük, seri HARP-Q'ya göre 0,000012'den küçük. Her istem ve kip
içinde iki tekrardaki skor dosyaları bire bir aynı. Ayrı CUDA testinde dört
farklı kesme uzunluğunda sonraki iki gerçek girdi eklendi; 32 katmanın 64 K/V
tensörü de reddedilen geçmişi hiç görmemiş kontrolle GPU'da tam eşleşti.

Bu, **bir tekrarlı istemde aynı mekanizma için** donmuş zaman kapısının
geçildiğini gösterir. [Önceki aynı tavanlı llama.cpp testlerinde](GGUF_RESPONSE32.md)
Q4_K_M ve Q6_K daha hızlı bitmişti; 91,62 s bu kontrollerden hızlı değildir.
Yeni zamanlamalar onlarla aynı blokta iç içe alınmadı. Özgün modelin kalitesi,
eğitilmiş MoE veya ikinci GPU hakkında yeni bir sonuç yok.

## Önceden sabitlenen genişlik kontrolü

Mekanizma örneklerindeki tasarruf miktarına bakarak yeni istem **seçme**.
Aynı sabit 64 satırlık dosyadan 3, 11, 19, 27, 35, 43, 51, 59. Her satırın ilk
16 ID'sinden aynı W4 Mistral, EOS/32'ye kadar kendi greedy devamını üretir;
korpusun devamı verilmez. Sekiz bağımsız isteğin KV'leri ayrıdır; bu taramada
ağırlıklar sekiz istek arasında paylaşılır. Bu, sekiz ayrı gecikme testi değildir.
Her gerçekleşen geçmiş üzerinde aynı öneri kuralını çevrimdışı yeniden oynat.
İlk EOS dahil tüm sonuçlar kalır. Sekiz istemin en az dördü üç veya daha fazla
geçiş kazanıyorsa **ve** toplam seri decode geçişlerinin en az %10'u kalkıyorsa,
geniş bir seri/aday gecikme deneyine geçmek için ön sinyal var. Aksi halde
seçilmiş tekrarlı metinde mekanizma göstermekle sınırlı kal; genel hız iddiası yapma.

**Gerçekleşen tarama:** Sekiz ayrı geçmişte toplam 256 gerçek W4 çıktı
tokenı üretildi, hepsi 32 sınırına ulaştı. Sekiz istekli çalıştırmanın
47 ileri geçişinde etkin istekler ve tüm paket sayaçları manifestle uyuştu.
Çevrimdışı teklif kuralının sonuçları:

| Girdi satırı | 3 | 11 | 19 | 27 | 35 | 43 | 51 | 59 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Önerilen token | 12 | 8 | 9 | 6 | 23 | 0 | 3 | 8 |
| Önlenebilir decode geçişi | 12 | 0 | 1 | 4 | 10 | 0 | 0 | 3 |

Toplam 30/248 (%12,10), dört istemde en az üç geçiş. Ön sinyal kapısı
geçti; **sekiz istemde %12,10 hızlanma ölçülmedi**. Bunlar seçili
W4 hedefinin metinleri: kalitesi düşük bir modelin kendini tekrarlaması da
taslağa fırsat verebilir. Checkpoint kalitesi ve hız ayrı sınanmalıdır.
Panel `7ee7caaa3df74b0b57d0d6ba46dff645f1186f816dc54edcecd2e3b1a7524e25`;
yeniden kurulan istek/bayt denetimi
`86e09301d460e2003a1df76ee547ba8a66fe74c0a47199b447bc1d60d68e810b`.

**Sonraki doğrulama için kayıt:** aynı sekiz istemi tek tek çalıştır; tek
bir öneri kuralı, aynı iki yardımcı doğrulama yolu, aynı 2 GiB/2.560 MiB
tavanları. Artan satır sırasında başlayan kip seri/aday olarak dönüşümlü
olsun ve her satırda diğer kip de çalışsın (16 soğuk süreç). Başarısız
koşu, erken EOS ve hiç eşleşme olmayan istemleri dışlama. Her iki serbest
çıktıyı, tüm skorları ve gerçek ağırlık baytlarını karşılaştır; sekizli toplu
tarama ile bağımsız tek-istek yolunun farklı karar aldığı durumları ayrıca
göster. Toplam tamamlanma süresinde ≥%8 düşüş, hiçbir istemde >%5 gerileme
ve tüm seri/aday yanıtlarının eşliği olmadan genel kullanım için ilerletme.
Geçse de bu küçük, önceden geçmişleri görülmüş tarama, kör dergi testi değildir.

Bu protokolün gerçek tek-istek ölçümleri ve ayrı özgün-model kontrolü
[sekiz istemlik doğrulama](CONFIRM_EIGHT.md) sayfasında izlenir.

## Yeniden çalıştırma

```bash
B=/home/ilkergalipatak/harpq-budget.Q3WGPJ
I=/home/ilkergalipatak/harpq-upper-test.IIZMMv/inputs/ids.npy
L=/home/ilkergalipatak/harpq-authclock.wDE0M9/helper/native/cuda/libharpq_torch_projection.so
P=/home/ilkergalipatak/harpq-response32.1FJege/proof
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
# Yeni zamanlama için: aynı doğrulanmış girdilere sahip boş, özel bir fixture kullan.
"$PYTHON" scripts/history_verify32.py --root "$B" --ids "$I" --library "$L"
# Var olan sekiz koşu için bağımsız, GPU gerektirmeyen rapor; çıktı önceden bulunmamalı.
"$PYTHON" scripts/audit_history_verify32.py --root "$B" --ids "$I" --proof "$P" --out YENI_SONUC.json
# Aynı denetime ek olarak gerçek GPU KV geri alma testi, normal CLI ve sekiz istem:
bash scripts/finish_history_verify32.sh "$B" "$I" "$L" "$P" YENI_KANIT_DIZINI
"$PYTHON" scripts/audit_history_panel.py --panel YENI_KANIT_DIZINI/panel.json \
  --ids "$I" --package "$B/fixtures/full" --out YENI_PANEL_DENETIMI.json
```

Normal kullanıcı yolu `scripts/generate_packed.py --history-verify` ile açıkça
seçilir; varsayılan yol seridir. Bu ilk sürümde yalnız `--model mistral-repaired
--prefix 2`, tek istek akışı; bir taslak grubunda artık paket eksilirse grup
iptal edilir, o gerçek token yeniden hesaplanır ve istek seri tamamlanır. Etkin
KV hiçbir durumda SSD'ye sayfalanmaz.

**Bütçeli komut:** [iki-zarflı kör çalışmanın](BLIND_DENSE.md) ardından
aynı seçenek sabit W4'e ek olarak, ileri geçiş başına 4 GiB okuma sınırı,
W4/W6 adayları ve 256/256 veya 256/1280 MiB paket cache'i için açıldı.
Fazladan bir taslak model yüklemez. Gruplama yalnız son tam ileri geçişte
fallback olmadığında ve güncel dört prefix'in okuma teklifleri o geçişinkiyle
aynıysa başlayabilir. Soğuk W4 → sıcak W6 geçişinde tek doğru tokenla
ilerler; grup içinde nominal teklif değişirse o grubun ID'lerini yayımlamaz.
Kullanmak için Ubuntu'da:

```sh
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
B=/home/ilkergalipatak/harpq-budget.Q3WGPJ/fixtures
L=/home/ilkergalipatak/harpq-authclock.wDE0M9/helper/native/cuda/libharpq_torch_projection.so
PYTHONPATH=src:scripts "$PY" scripts/generate_packed.py --model mistral-repaired --assets "$B" --library "$L" \
  --prompt 'one two three, one two three, one two' --max-new-tokens 8 --stream --history-verify \
  --aligned-read-budget-bytes 4294967296 --eligible-prefixes 2 3 --cache-mib 256 1280 \
  --compact-ram --extent-reads --trusted-demand-sha256 5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430
```

Bu komut paket okumalarını ve cache kapasitesini sınırlar; kendiliğinden
cgroup veya GPU istemci tavanı koymaz. Seçenek verilmezse seri yol
değişmez. İki cache düzeninde seri ve doğrulamalı çıktıları yeni bir
dizine almak ve kontrol etmek için `scripts/budget_history_cli.sh`
kullanılır. Komut deneyi kör panelin yerine geçen bir süre ölçümü değildir.

RTX 4090'da dört yeni CLI süreci (seri/doğrulamalı × iki RAM cache'i)
başarıyla tamamlandı. Dördü de sekiz ID'yi canlı sırayla yayımladı:
`[1712,28725,624,989,1712,28725,624,989]` (“three, one two three, one two”).
Dar cache'te tüm geçişler W4; genişte ilk sekiz prompt konumu W4, sonra
W6. İki doğrulamalı kolda da 4/4 aday kabul edildi, **7 → 3** decode
geçişi. Yalnız decode'da hizalı SSD paketleri 256 MiB RAM cache'inde
22,785 → 9,765 GB; 1.280 MiB cache'te 28,336 → 12,144 GB.
Kaynak `741d729`; Ubuntu `harpq-blind.C4RI7z/budget-history-cli/audit.json`,
SHA-256 `cbb808195e69de66d4df7bc1ebc72cbbc89b0dad18bbca9b76dc90aa0768a904`.
441 Ubuntu Python testi, smoke, iki golden ve demo geçti. Bu istem önceki
işlev kontrolünde kullanılmıştı; yeni bağımsız kalite örneği değildir.

RTX 4090'da bu komutun serbest metin kontrolünde, “Türkiye'nin başkenti”
girdisinin sekiz çıktısı iki yolda aynıydı; taslak yoktu (7 → 7 decode).
“one two three, one two three, one two” girdisinde her iki yolun sekiz
çıktısı “three, one two three, one two” idi; 4/4 taslak kabul edildi, 7 → 3
decode geçişi. Bunlar işlev testidir, yukarıdaki sınırlı koşuların ek hız
örnekleri değildir.

Ölçüm kaynağı `0bb1af7`; denetim ve CLI kaynak ağacı `dbf1bf5`. Sekiz koşu
raporunun SHA-256'sı `b611bbd550352501cd9682550f24a15658ad4fd7e604a44b9480a6928a1d6e8e`;
Ubuntu kanıt kökü `/home/ilkergalipatak/harpq-verify32.KL3D7C`. Ham model
ağırlıkları ve skor dosyaları depoya eklenmedi.

Her iki makinede 407 Python testi, smoke, demo ve iki golden kontrolü geçti.
Mac'in native CPU derlemesinde 13 test geçti, 20 platforma özel test açıkça
atlandı. Zamanlamadan sonra Ubuntu'daki ölçüm kitaplığının Release/SM89
CUDA ve io_uring testlerinin 33/33'ü geçti (atlama yok).

## TinyLlama-1.1B: dört gerçek token ve iki ayrı referans

Aynı checkout ile, mevcut doğrulanmış paketten tüm 22 katman RTX 4090'da
yeniden çalıştırıldı. Bu, Mistral'a özel taslak seçeneği değil; normal
talep üzerine paket okuma yolunun regresyon kontrolüdür. Her istem bağımsız,
bir prefill ve üç decode geçişi; seçilen hassasiyetler W4/W6/W6/W6.
Her geçişte 537.788.416 B hizalı okuma, alt hassasiyete düşüş yok. Hatalı
tablo özetiyle hiç token yayımlanmadı. Referanslar ayrı süreçlerde üretildi.

| İstem | Paket akışının dört tokenı | Aynı kuantize ağırlıkların yoğun referansı | Özgün FP32 model |
|---|---|---|---|
| The sky is | `the limit.\n` | aynı 4 ID | aynı 4 ID |
| The sun is | `rising in the east` | aynı 4 ID | `shining, the` |

Bağımsız yoğun hesapla 8/8 eşleşme, uygulamanın bu iki girdide paketleri
doğru yürüttüğünü gösterir; FP32 eşdeğerliği veya genel dil kalitesi değildir.
[Komutlar](AUTH_WORKER.md#tekrar): çıktı için yukarıdaki
deney kökünün `tiny/` dizini kullanıldı; özgün kontrol ayrıca
`scripts/replay_tiny_read_limit.py --original /home/ilkergalipatak/harpq-model-pilot.XXprIs/assets/model`
ile aynı CLI makbuzunu okudu. Rapor SHA-256: yoğun kuantize
`1e421a49d389f6923d744aec51bacf2e70b61011b7e1bf1429e575923bac0aa4`,
özgün FP32 `90013fafeddb0ebd4917255e6857f422007c6461646056bababd7e16945c531f`.

### TinyLlama, Mistral için doğrudan token ID taslağı veremez

Ubuntu'daki iki yerel `tokenizer.json` dosyasının `model.vocab` alanları
karşılaştırıldı. Her biri 32.000 farklı ID içeriyor; parça dizgesi **ve**
numarası aynı olan yalnız 270 giriş var. Aynı dizgenin iki sözlükte de
bulunduğu 24.184 girişin 23.914'ünde numara farklı. Örneğin `▁the`
TinyLlama'da 278, Mistral'de 272. Normalizasyon ve ön parçalama
ayarları da aynı değil. Dosyaların SHA-256'sı sırasıyla
`bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e`
ve `11c08db21487c885d8c792180f0be237f6a261b89a46f128a6a80a3aa4bd1720`.

[Önceki iki Mistral W4 isteğinde](AUTH32.md) seri A ve B'nin 32'şer
çıktısı eşitti. İlk token hariç satır 7'deki 31 pozisyonun 28'inde,
satır 31'dekinin 30'unda Mistral çıktı parçasının yazımı TinyLlama
sözlüğünde vardı. Bunların sırasıyla yalnız 3 ve 3'ünde sayısal ID
aynıydı. Tekrar: `harpq-response32.1FJege/proof/measured.json` özetini
`521bdb2ab382b3ed8cccd7fb7f27a1dba1471985cbc6abdcfe95963667583c51`
ile doğrula. Her `response32-r{7,31}-serial-A` kaydının `tokens[1:]`
öğelerini Mistral sözlüğünün tersinden dizgeye çevir; TinyLlama sözlüğünde
üyeliği ve ID eşitliğini ayrı say. Kör panel kullanılmadı.

Bu bir **sözlük kontrolü**, taslak kabul oranı değil; burada TinyLlama'ya
öneri ürettirilmedi. Gelecekte yardımcı model denenirse, hedef ID'sine
güvenli dönüşüm ve hedefin greedy doğrulaması gerekir. Ayrıca yardımcının
ağırlıkları ve KV'si aynı istemci bütçesine dahil edilmelidir. Çalışan
geçmiş-kopyalama yolu yalnız hedefin kendi ID'lerini kullanır, bu
dönüşüme ihtiyaç duymaz ve bu ön kontrolde değiştirilmedi.

**Ayrıca FP16 taslak bu zarfa sığmaz.** Yerel TinyLlama safetensors
başlığındaki 201 F32 tensör toplam 1.100.048.384 parametre. Bunları yalnız
16 bit ile GPU'da tutmak bile 2.200.096.768 B ister. Deneyin sabit Mistral
paket makbuzunda 67 sürekli yerleşik ortak tensör 1.049.640.960 B.
Yalnız bu ikisinin toplamı 3.249.737.728 B: 2.560 MiB istemci tavanından
**539,19 MiB fazla**. Henüz paket cache'i, iki modelin KV'si, CUDA bağlamı
ve çalışma alanı eklenmedi. Bu, fiziksel 24 GB kartta çalışamama iddiası
değil; karşılaştırmanın aynı bellek zarfını koruma zorunluluğudur.
TinyLlama başlık SHA-256'sı `fc32678ad25e71c2af992f291fa83671f45e39120236b9e5aaf5a98718af32d7`
(ilk sekiz uzunluk baytı hariç); Mistral makbuzu `d29f0e0c51b7e756e827afaef25bfb90ae06f224a7998126a061bd41cb48e6a7`.
Bu alt sınır için ağırlık payload'ı okunmadı veya GPU tahsis deneyi yapılmadı.
