# Mistral-7B: 4 GiB'de hangi ağırlık nerede kalmalı?

[Disk bekleme ölçümü](MISTRAL_K_STALL.md) 4 GiB'de sıcak SSD beklemesinin
sıfır olduğunu gösterdi. Her token için RAM'den GPU'ya giden 772.276.224
baytın tamamı attention ağırlığıydı. Üç ayrı hipotezi, birbirinin sonucunu
ödünç almadan, tam Mistral-7B-v0.1 canlı istekleriyle sınadık.

**Koşullar:** WSL2/Linux 6.6.87.2, ext4, fiziksel RTX 4090 GPU 0,
sürücü 610.88, Threadripper PRO 9955WX, PyTorch 2.7.1+cu126, sabit
b6000 ggml, sekiz CPU dot işçisi. 4 GiB host cgroup (gözlemci dahil),
swap sıfır. Her deneyde aynı iki geliştirme metni: WikiText satır 1 kendi
greedy geçmişi, Shakespeare satır 3 ortak metin geçmişi. Batch 1, 16
girdi, ilk token ile sonraki yedi varış aralığı; ek ısınma yok, iki
ters sıra. Ağırlıklar her yeni süreçte yalnız isteğe göre açılır. Özel
dosyaların guest cache'ten çıkarıldığı başlamadan önce doğrulanır.
Aktif KV GPU'da. Tüketici duvar saati ve canlı süreç I/O'su ayrı ölçüler.
WSL eşit toplam istemci VRAM'ini kanıtlamaz. Bu test yeni bir kuantizer
değil, aynı doğrulanmış HQKA K-ağırlıklarının yürütme biçimini sınar.

## 1. Ortak Q/K/V girdisi: daha az ağırlık aktarımı, daha yüksek ortalama

12 süreç. Eski yol Q/K/V ağırlıklarını GPU'ya taşır. İki alternatif
yalnız üçü de gerçekten RAM'deyse çalışır ve aynı iki-terimli Q8 host
dot'unu kullanır. Ayrı yolda her matris için giriş ve çıkış taşınır.
Grupta blok başına bir giriş kopyalanır, aynı vektörle üç dot hesaplanır,
üç çıkış tek GPU aktarımında döner. Native dot aktivasyonu hâlâ her
çarpımda niceler. Q ve K'nın rotary satır düzeni korunur. Ayrı/group
arasında tam skor dosyaları **birebir aynı**.

| Yol | Sıcak ort. / p50 / p95 (ms/token) | Q/K/V çağrı grubu | Ağırlık H2D (B/token) |
|---|---:|---:|---:|
| Eski GPU | 220,41 / 165,24 / 401,51 | — | 772.276.224 |
| Ayrı CPU | 250,45 / 228,98 / 388,58 | 96 | 301.989.888 |
| Ortak girdili CPU | 234,28 / 222,96 / 366,12 | 32 | 301.989.888 |

Grup ayrı CPU yolundan %6,46 hızlı, ama eski GPU yolundan **%6,29 yavaş**;
eski GPU'ya karşı dört çift de kayıp. Q/K/V aktivasyon D2H'si
1.572.864 → 524.288 B/token; aktivasyon H2D'si 786.432 B/token olarak
kaldı. Tümü aynı sekiz seçimi yaptı, tam skor GPU toleransı geçti.
Q/K/V'yi CPU'ya almak varsayılan değil. P95 düştü diye ortalama kaybını
başarıya çevirmiyoruz.

## 2. RAM'deki FFN'yi yalnız ilk kabulde düzenlemek

Sekiz yeni süreç. Her iki kol aynı derlenmiş host ikilisini kullanır.
Kontrol her çarpımda GGML satırını geçici alana kurar. Aday, tam önekli
55 FFN'nin her birini ilk doğrulanmış okumada aynı bayt sayısıyla
**sıkıştırılmış** GGML satırlarına bir kez dönüştürüp split kopyasını
bırakır. Dönüşüm sırasında bir geçici matris olabilir: kalıcı eşitlik
süreç zirvelerinin de eşit olduğu anlamına gelmez. Toplam dönüştürülen
payload 2.058.878.976 B; ortalama ilk kabul işi 263 ms/istek.

Sıcak ortalama 224,40 → 212,28 ms/token (**%5,40**); p95 393,33 →
375,86 ms. Dört çift daha hızlı ama önceden belirlenen %10 eşiği yok.
55 host FFN'nin dot çağrıları toplamı 53,61 → 49,77 ms/token.
Tam skor dosyaları kontrolle aynı, SSD ve ağırlık H2D değişmedi.
Bu deneysel yol sonraki yerleşim deneyinde **kullanılmadı**.

Ayrı bir GPU testinde isteğe bağlı residual yokken geçerli base'in
prefill'den sonra transfer yolunda yanlışlıkla reddedildiğini yeniden
ürettik. Eksik slot artık doğrulanmış mevcut önekle hesaplar; residual
gelirse tekrar okumada tam zinciri kabul eder. Bozuk dosya doğrulaması
atlanmaz. Q4_K ve Q6_K native satırları tekrar öneklere ayrılabildi;
satır düzeni ve iki-terimli dot eski gösterimle aynıdır.

## 3. Aynı iki kapasiteyle attention öncelikli yerleşim

Yerleşim yalnız manifest ve eski adres planından türetilir; metin, skor
ve gecikmeler optimizasyona girdi değildir. İki kümenin (attention ve
FFN) erişilebilir tamsayı toplamlarını hesaplayıp GPU'daki attention
baytını ençokluyoruz. Toplam **2.831.155.200 B RAM ve 1.354.235.904 B GPU**
blok payload'ı birebir sabit; embedding, çıkış, KV, çekirdek ve hard
host sınırı değişmez. Kalan bütçeler bölünmemiş matrislerle doldurulur.
Bu, 4 GiB'deki bütün projeksiyonların iki tier'a sığdığı duruma özgü;
2 GiB'deki SSD yerleşim kuralının yerine geçmez.

RAM attention 128 → 3 matris, ağırlık H2D 772.276.224 → 7.077.888
B/token. RAM'de hesaplanan FFN 55 → 80. Ağırlık kodları aynı, ancak
FFN'nin CPU veya GPU'da hesaplanması yuvarlamayı değiştirir: bu kolda
bit eşitliği varsayılmaz. Her karşılaştırılabilir 32.000 skorda
`abs(Δ) ≤ .002 + .002 × abs(ref)`, sekiz eşit seçim ve eski GPU
referansına ek olarak önceki düzeltilmiş başlıkla eşlik aranır.

Sekiz yeni süreçte eski / yeni sıcak ort. **207,91 / 161,10 ms/token**,
p50 160,63 / 137,83, p95 395,41 / 271,58. Ortalama kazanç **%22,52**;
dört çift %31,27 / %22,85 / %22,22 / %11,80. İki yolda da sıcak süreç
okuması sıfır, bellek zirveleri 4.206.133.248 / 4.214.718.464 B,
TTFT 12,99 / 13,20 s. En büyük fark tam GPU referansına göre 0,001524,
tolerans dışı skor yok, aynı sekiz seçim. Bir ortak metindeki sekiz
hedefin NLL'si 3,558363 → 3,558456; kalite genellemesi değil.

Yeni yerleşimde FFN çağrılarının içinde, token başına GPU→CPU sınırı
24,46 ms, host çarpımı 66,22 ms, CPU→GPU sınırı 23,71 ms ölçüldü.
Sınır süreleri önceki GPU işini beklemeyi de içerebilir; saf DMA
gecikmesi değildir. H2D ağırlık baytı %99,08 azalırken token süresi
%22,52 azaldı. Tek başına bant genişliği model hızını açıklamıyor.

## 4. Aynı yerleşimle llama.cpp dış kontrolü

Sekiz ek süreç, aynı geçmişler, iki ters sıra. Sabit llama.cpp b6000
Q4_K_M, 14/33 GPU katmanı ve sekiz CPU iş parçacığı. Tüketicinin gördüğü
süre ve süreç sayaçları:

| 4 GiB host | HARP-Q | llama.cpp |
|---|---:|---:|
| Sıcak ort./p50/p95 (ms/token) | 161,97 / 152,78 / 275,27 | **57,95 / 56,28 / 66,17** |
| İlk token (s) | 13,04 | **4,86** |
| Sıcak süreç okuması (B/token, ort.) | 0 | 58.807 |
| Ölçülmüş host zirvesi (B) | 4.216.274.944 | 4.294.967.296 |

HARP-Q sıcak ortalamada **2,80 kat** süre aldı; dört çiftte de kayıp.
Okuma rakibin medyan tokenında da sıfır: fiziksel SSD hız farkı sonucunu
çıkarmıyoruz. İki motor kendi sekiz seçimlik referansıyla uyumlu.
Bu turda 36 gerçek model istemcisi tamamlandı; süreç sınırı aşımı,
swap veya OOM yok. 2 GiB'nin önceki sıcak kazancı [ayrı bir
karşılaştırmadır](MISTRAL_K_STALL.md); iki bütçede yayın eşiği geçilmedi.
Native Ubuntu'ya salt-okunur erişim kontrolü yine zaman aşımına uğradı.

**Karar:** 4 GiB'de attention öncelikli yerleşimi geliştirme karşılaştırması
olarak tut, CPU Q/K/V'yi veya satır adayını varsayılan yapma. Mevcut rakip
ortalamasının %10 altı 52,15 ms/token: yalnız taşınan son 7 MB'yi
kaldırmak yeterli değil. Senkron host FFN çarpımları bile iç koşuda
ortalama 66,22 ms sürüyor. 26 blokta üç FFN de aynı RAM tier'ında.
CPU tarafında ortak gate/up girdisi ve native dot işinin maliyeti ayrı
denenebilir; GPU'daki aktivasyon ve KV korunmalı. İki bütçenin hâlâ
kaybettiği **ilk token** için öncelikli bağımsız deney, daha önce ölçülen
4,3–4,4 s soğuk doğrulama/hazırlık süresini ayrıştırmak; CRC32C, gövde ve
çerçeve SHA-256, parent ve manifest doğrulaması kaldırılmayacak.

## Kanıtı yeniden denetleme

Model dosyaları ve ham skorlar Git'te değil. WSL çalışma dizinleri
`$r/kqkv.xaQZjA`, `$r/krows.pTiPwa`, `$r/kplace.D07IQj`.
Her biri için `src` iç deneyin anlık görüntüsü; son dizindeki `wire-src`
dış deney, doğrulama ve testler içindir. Mac kopyalarından GPU
gerektirmeyen denetimler (depo kökünden):

```sh
export PYTHONPATH=src:scripts
h=build/khead-gXcQiS
q=build/krequests-qsSTeu
x=build/ktransfer-RIqH5J
m=build/kanchor-Zb7skB/packs/manifest.json
p=build/kplace-D07IQj
rows=d129131aed80f896c12a391c38402f0f968c9024e337826164bdd640b6ec2633
primary=0a8755d3e93f4ee90cd0769628e55feefc8392353638a80df32d1950f0b660cc
seal=7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57
python scripts/audit_k_qkv.py build/kqkv-xaQZjA "$h" "$q" "$x" "$m"
python scripts/audit_k_qkv.py build/krows-pTiPwa "$h" "$q" "$x" "$m" --row-sha "$rows"
python scripts/audit_k_qkv.py "$p" "$h" "$q" "$x" "$m" --placement
python scripts/audit_k_wire.py "$p" "$q" "$m" "$primary" "$seal" --head-fixture "$x" --layout
```

İlk üç SHA-256 sırasıyla
`bffb4968d403a6a94baef03001f836749f0a4bda9b65b2db59da29d7588b9166`,
`e1e17d59c1acd2dc5788ed19dce079e935f2a816a4e76f1fe8d2891a70e8d0cf`,
yukarıdaki `primary`. Satır ikilisi için Ubuntu G++ 15.2.0,
`-std=c++17 -O3 -march=native -fopenmp -fPIC -shared`,
[aynı b6000 başlık ve kütüphaneleri](MISTRAL_K_HOST.md). Diğer iki
deney özgün d6d52f8c… host ikilisini kullanır. Sırasıyla
`launch_k_host.py --qkv`, `--rows`, `--placement`. Yalnız iç eşiği
geçen yerleşim `launch_k_wire.py --layout` ile dış kontrole girer.
Dış denetim SHA-256: `369b871d048956f673fbab7f015a4822f2ba5912074b1e07615bde54e0465356`.
Dört denetim Mac ve WSL'de aynı. WSL'de 768 Python testi geçti;
Mac'te 752 geçti, 16 platform testi gerekçesiyle atlandı. Mac CTest:
13 geçti, 20 platform atlaması. Linux testleri zamanlama istemcileri
tamamlandıktan sonra çalıştırıldı.
