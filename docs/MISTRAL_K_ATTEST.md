# Mistral ilk erişim: yayıncı tarafından doğrulanmış parça özetleri

Ön kayıt. Soru: önceki 2,53–2,56 s ilk erişim doğrulamasının yeterli
bir kısmını **doğru paketi okumaya devam ederek** kazanabilir miyiz?
Paketler ve manifest değişmez. HQAT0001 isteğe bağlı dış kanıttır;
kimliği güvenilir kurulumdan ayrıca sabitlenir, dosyanın kendi yanında
yazılı özeti tek başına güven kaynağı değildir. Üretici bütün çerçevelerin
dosya/gövde SHA-256, CRC32C, başlık, dolgu ve üst aşamasını doğrulamadan
kanıtı yayınlamaz. Deneyde orijinal paket ve özel ölçüm kopyasından
bağımsız üretilen iki kanıt bayt bayt eşleşmeli.

Tablo özgün manifest ve sıralı decoder envanterine bağlanır. Her kayıtta
doğrulanmış gövde SHA-256'sı ve **hizalı dosyanın tamamının** sıralı
1 MiB parça SHA-256'ları vardır. İlk erişimde dört CPU işçisi yalnız
talep edilen tek çerçevenin parçalarını doğrular. İstemci gerçek gövdeden
CRC'yi, başlık ve bağımlılığı, dolguyu kontrol eder. Tüm işler bitmeden
tampon geri verilmez. Sonraki bir residual yoksa geçerli önceki önek
çalışır; bozuk dosyadan veya geçersiz kanıttan sessiz geçiş yok.
Sıcak tekrar kanıtının semantiği aynı. Dijital imza dağıtımı bu deney değil.

Mekanizma: WSL host CPU, 224 gerçek decoder projeksiyonu/480 çerçeve.
2/4 GiB GPU deneylerinin ilgili saklama yerleşimleri, iki ters sıra,
kontrol ve kanıtlı okuma. Dosya okuması ve dönen gövdelerin bağımsız
SHA karşılaştırması doğrulama saatinin dışında. İstemci kuruluşu ve
tablonun yüklenmesi dahil. İki çiftin de hızlı, ortalama doğrulama ve
kuruluş tasarrufunun ≥%31 ve önceki ölçümlü TTFT'nin ≥%10'u olması,
o bütçede GPU A/B'ye izin verir. Bu CPU mekanizma testi model üretimi
veya bellek tavanlı GPU ölçümü değildir.

GPU iç kapısı (yalnız geçen bütçe): Mistral-7B-v0.1 tam HQKA, GPU 0,
batch 1, 16 giriş, 8 seçim, aynı iki metin/geçmiş ve iki ters sıra.
Dört çiftin hepsi daha hızlı, ortalama TTFT ≥%10 düşük, sıcak ortalama
ve p95 en fazla %5 kötü, tam skor/yerleşim/KV/veri faturası eş,
host zirvesi bütçe içinde ve swap sıfır. Tablo sayfaları da süreçten
önce soğuk olmalı, doğrulaması süreç saatinde. Çevrimdışı kurulum
bedeli ayrıca görünür; sonucu llama.cpp üstünlüğü olarak yorumlama.

## Ölçülen sonuç

**İlk doğrulama hızlandı. 2 GiB sıcak p95 sınırını kaçırdı; 4 GiB'de
aynı HARP istemcisine karşı kazanım, dış kontrolü yenmeye yetmedi.**
Varsayılan dosya biçimi, okuma ve yerleşim değişmedi.

İki özgün Mistral-7B-v0.1 shard'ı WSL'de vardı; ölçümden sonra yerel
14.483.498.040 bayt yeniden okundu, her iki SHA-256 da
[`mistral_spec.py`](../src/harpq/mistral_spec.py) ile eşleşti. İndirme yok.
RTX 4090 fiziksel GPU 0, Windows sürücüsü 610.88, WSL2 Ubuntu/ext4,
Threadripper PRO 9955WX, PyTorch 2.7.1+cu126, CUDA 12.9/SM89; batch 1,
16 girdi, 8 seçim, ek ısınma yok. WikiText satır 1 kendi greedy geçmişi;
Shakespeare satır 3 ortak geçmiş. İki ters sıra. Her istemci yeni, ağırlık
dosyalarının guest sayfaları soğuk, swap 0. Kanıtlı istemcide tablo da
salt okunur ve 39 sayfası başlangıçta yerleşik değil. SSD aygıtının
dahili önbelleğinin soğuk olduğu iddia edilmiyor. WSL koşusunda eşit
toplam istemci VRAM'i doğrulanmadı.

Üretici kanıtı 7,048 s, ayrı ölçüm kopyasından ikinci üretim 6,874 s.
İki çıktı bayt bayt aynı: **156.232 B**, 480 çerçeve, 4.400 parça,
4.187.357.184 hizalı dosya baytı. Bunlar istek başına hazırlık maliyeti
değil; tablo **tek başına** ağırlıkları geri kurmaz. Her istekte tabloda
sabitlenmiş özetle gerçek talep edilen çerçeve karşılaştırılır.
Host mekanizma kontrolünde kurulum + ilk doğrulama toplamı ortalamada
2/4 GiB yerleşimi için sırasıyla %56,73 / %49,22 azaldı. Sekiz turda
dönmüş gövdelerin sıralı birleşik özeti, tablodan bağımsız yeniden kurulan
aynı özetle eşleşti. Bu yüzdeler TTFT değil.

### Aynı HARP yolu, yalnız doğrulama farklı

Bütçe başına 4 eşlenmiş istek ve kol başına 28 sıcak aralık. İlk token
saati süreç doğmadan hemen önce başlar, tablonun yüklenmesini içerir.
16/16 süreç tamamlandı, OOM yok. Tam sözlük skorları (8 × 32.000 FP32),
yerleşim, giriş/tokenlar, GPU KV, dosya ve yükleme faturaları kontrolle
eşleşti. İlk forward 224 projeksiyon; daha önceki aşamalara bağımlılık
korundu. Sıcak doğrulama için tekrar okunanlar yeni ilk erişim sayılmadı.

| Host RAM | İlk token, eski → kanıtlı | Sıcak ort., ms | Sıcak p95, ms | Ön kayıt kararı |
|---|---:|---:|---:|---|
| 2 GiB | 8,040 → 6,595 s (−%17,97) | 776,73 → 784,78 | 808,36 → 875,01 | Geçmedi: p95 +%8,24 |
| 4 GiB | 7,850 → 6,348 s (−%19,13) | 124,16 → 119,17 | 193,71 → 176,36 | Geçti |

Her iki bütçede dört TTFT çifti de iyileşti. 2 GiB kanıtlı kolun en yavaş
beş sıcak aralığı da aynı ilk sıra/kendi geçmişi isteğine ait. Bu bir
nedensellik sonucu değil; isteği dışlamadık, p95 eşiğini değiştirmedik,
o bütçede yeni bir dış koşu yapmadık.

### Geçen bütçede yeni llama.cpp karşılaştırması

4 GiB bütçede sekiz yeni süreç; yukarıdaki HARP kontrolünün saatleri
yeniden kullanılmadı. Dış kontrol aynı Q4_K_M, llama.cpp b6000,
14/33 katman GPU; her iki kolda varsayılan işçi bekleme politikası.
HARP HQKA tam önek, aktif KV GPU'da. Skorlar HARP'ın kendi dondurulmuş
kaydına bit bit eşit; motorlar arası bit eşitliği veya yeni PPL sonucu değil.

| 4 GiB, kol başına 4 istek | TTFT | Sıcak ort. / p50 / p95 (ms/token) | Sıcak guest süreç okuması |
|---|---:|---:|---:|
| HARP, kanıtlı | 7,187 s | 118,32 / 105,84 / 174,81 | 0 B/token |
| llama.cpp Q4_K_M | 4,957 s | 55,43 / 54,05 / 61,29 | ort. 73.289 B/token |

Dört sıcak çiftin dördü de kayıp. En yüksek grup belleği HARP
4.210.655.232 B, kontrolde 4.294.967.296 B. Konuk okuma sayacı
fiziksel NAND trafiği değildir. Yalnız iki metin, her kolda 28 sıcak
aralık var. Bunu özgün 2+2+2+2 kuantizer için bir hız/kalite veya
yayın sonucu olarak kullanmıyoruz.

**Nerede zaman gidiyor?** Tüketici saatinde, süreç açılışı → READY ve
READY → ilk token sırasıyla HARP 3,252 + 3,935 s, kontrol 3,169 +
1,788 s. İlk-token farkının 2,147 saniyesi READY'den sonra. READY'nin
iki motorda aynı işlerin bittiği anlamına gelmediğine dikkat. HARP'ta
28 sıcak aralığın her birinde 80 RAM FFN çağrısı; çağrı sınırları
arasında giriş kopyası / CPU dot / sonuç dönüşü ortalama
5,91 / **64,41** / 6,24 ms. Bu süreler saf CPU çevrimi veya PCIe servis
süresi değil. Şimdiki ölçümde rakibin ortalamasından %10 hızlı olmak
için 68,43 ms/token, ilk-token oranını 1,05'e getirmek için 1,982 s
tasarruf gerekirdi. Yalnız bu 64,41 ms'nin tamamını aritmetik olarak
çıkarmak bile sıcak hedefi karşılamıyor; bu bir hızlanma tahmini değil.

**Karar:** Yalnız SSD'den daha az okumayı veya süreç açılışını
kısaltmayı 4 GiB çözümü olarak izleme. Sonraki dar deney, aynı 224
talepte ilk 16 girdi için K-açılımı + matmul sürelerini CUDA olaylarıyla,
dosya/doğrulama ve host beklemesinden ayrı ölçmek. Ölçmeden yeni bir
fused prefill çekirdeği yazma; eşzamanlı aralıkları toplama. Sıcak yol
için gerçek RAM FFN çalışma kümesini **ve** diğer yürütme işini azaltan
yerleşim gerekir. Başka bir aileye veya sert VRAM iddiasına geçiş yok;
[resmî ölçütler](CROSS_FAMILY_DECISION.md) değişmedi.

### Yeniden denetim

Kod: `0c225e4`, `17ee5e0`. WSL deney dizini `$r/kattest.OWOR0j`,
Mac'te yalnız küçük kanıtlar ve skorlar. Ağırlıksız tekrar:

```sh
export PYTHONPATH=src:scripts
run=build/kattest-OWOR0j
auth=build/kshaexpand-YLA3z1
fixture=build/ktransfer-RIqH5J
manifest=build/kanchor-Zb7skB/packs/manifest.json
python scripts/screen_k_attest.py replay "$run" build/kcopyscope-SzVBAK "$manifest"
python scripts/audit_k_slab.py "$run" "$auth" "$fixture" "$manifest" --attest-study
python scripts/audit_k_wire.py "$run" build/krequests-qsSTeu "$manifest" \
  3c161d1fadb1686ffc3c38b6b3afd92938ee49aad39e543ba3395a1245b61420 \
  7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57 \
  --head-fixture "$fixture" --expand-sha a9a211ee34d62278c3911ea9cb9f327226fd79d1697466fc71dd698eb0e6bc17 \
  --attest "$auth"
```

Üç çıktı Mac/WSL'de birebir aynı; sırasıyla SHA-256
`3fb4d30c24cc23a9c3b94c12e01c0e67cfe270d8bb1f580c32bc5eefd15c2dd9`,
`3c161d1fadb1686ffc3c38b6b3afd92938ee49aad39e543ba3395a1245b61420`,
`af6eb6a1fff38f43d4747bc045bb0bad4359db96f2e265d4e827440faadf6bd3`.
WSL'de 838/838 Python testi; Mac'te 816 geçti, 22 platform atlaması.
Native Mac CTest'te 13 geçti, 20 platform atlaması. Önceki kopya ve
dış kontrol denetimlerinin kimlikleri değişmedi.
