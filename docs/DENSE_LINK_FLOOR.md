# Mistral-7B: mevcut baytlarla konvansiyonel decode hızına ulaşılabilir mi?

**Karar:** 4 GiB RAM kolunda aynı W6 ağırlıklarını her token için yeniden
GPU'ya taşıyarak Q4_K_M'nin ölçülmüş sıcak decode hızına ulaşamayız.
2 GiB kolunda fiziksel bağlantılar bu olasılığı dışlamıyor; bu, şu anki
kodu yeterince hızlandırabileceğimizin kanıtı değil. Bu sonradan yapılan
tanılama [tamamlanmış dört-token deneyini](REPAIRED_ENVELOPES.md) kullanır;
[kör panelin](BLIND_DENSE.md) karar ölçütlerini değiştirmez.

## Hesabın sınırları

Ubuntu'da deney paketleri tek NVMe, `/dev/nvme0n1p4` (ext4); aynı
dosya sisteminde, tam ayrılmış ve boşluksuz. Aygıtın en yüksek PCIe hızı
16 GT/s ×4, RTX 4090'ınki 16 GT/s ×16. [PCI-SIG'in tek yönlü ham bağlantı
hızı](https://pcisig.com/faq?page=2) ile üst sınırlar sırasıyla **8 ve
32 GB/s** (ondalık). Bunlar fio/H2D sonucu **değil**: kodlama, protokol,
NVMe gecikmesi, hesaplama, doğrulama ve yazılım maliyeti sıfır kabul edildi.
İki bağlantı tam örtüşebilir: süre alt sınırı iki sürenin **en büyüğüdür**,
toplamı değil. HARP-Q baytları doğrudan paket ve ağırlık-H2D defterindendir;
NAND veya PCIe donanım sayacı değildir.

Tek istek, 16 girdi + 4 greedy çıktı, ısınma yok, iki tekrar, aynı dört
çıktı ID'si. Aşağıdaki hedef her tekrarda ilk tokendan sonraki **üç ayrı
aralığın medyanıdır**, p95 değil. HARP-Q'da her seri decode tam bir
ağırlık geçişidir. Varsayım önceki konumla birleştirilmeyen, aynı veriyi
isteyen bir geçiş; iki farklı precision'ın eşit kaliteli olduğu varsayılmaz.

| Sistem RAM / HARP-Q sıcak precision | HARP-Q yalnız aktarım ≥ | Q4_K_M hedefi A / B | Q6_K hedefi A / B |
|---|---:|---:|---:|
| 2 GiB / W4 | 406,87 ms | 625,34 / 628,37 ms | 993,10 / 1.007,89 ms |
| 4 GiB / W6 | 506,00 ms | 43,21 / 43,38 ms | 313,53 / 301,70 ms |

4 GiB kolunda bir geçiş **4.048.015.360 B SSD + 5.294.946.304 B H2D**.
Q4 hedefinde gerekli en küçük azaltma: SSD'de %91,43–91,46, H2D'de
%73,78–73,89. Baytlar aynı kalacaksa ve amaç sürekli ortalama üretimse,
bir geçişten **en az 12 doğru token** çıkmalı; bu yalnız gerekli bir koşul
ve tekil token gecikmesi garantisi değil. Mevcut tek-istem geçmiş
doğrulayıcısı üç taslak + bir hedef, yani **en çok dört** token verir.
Q6'yı hedeflemek de aynı baytlarla tek-token geçişini dışlıyor; alt sınır
en az iki token/geçiş.

**Yalnız yerleşimi düzeltsek?** Tam 224 projeksiyonun 6.979.321.856
ağırlığı vardır. Tüm kodları aynı sabit genişlikte tutup scale, padding,
metadata, KV ve ortak model parametrelerini tamamen bedava saydık. Hâlâ
her ağırlığı bir kez kullanan tek-token GPU hesabında mevcut ayrılmış
cache'ler ile iyimser alt sınır dar/geniş kolda 369,10 / 452,98 ms'dir.
4 GiB sistem RAM'inin ve 2,5 GiB GPU tavanının **tamamı** sadece kodlara
ayrılsa bile W6'nın GPU'ya geçmesi gereken en az **2.550.136.832 B**,
tek başına **79,69 ms** eder. Bu ideal yerleşim bir uygulama değildir.
Farklı temsil, ağırlık sıkıştırma/yeniden üretme, farklı yerde hesaplama,
sparse uzmanlar veya aynı okumada birden çok doğru token bu varsayımı
değiştirir. Daha hızlı bir GEMV/GEMM tek başına değiştirmez.

**Soğuk baştan sona süre farklı bir sorudur.** İlk tokendan önceki işi ve
tüm beş ağırlık geçişini birlikte ele aldığımızda dört-token alt sınırı
dar/geniş için 2,102 / 2,499 s; Q4 ve Q6'nın gerçek bitişlerinin altında.
Dolayısıyla bu kısa deneyden rakibin *soğuk toplam süresinin* fiziksel
olarak erişilemez olduğu söylenemez. Daha uzun kör panel için iki yöntemin
ortak çıktı sayısı alınır. Son token doğrulama grubunun ortasındaysa grubun
tümü, sonraki grubun ise sıfır baytı sayılır. Altı bağımsız sürecin
sınırları toplanır; hata varsa o bütçeye toplu karar verilmez.

## Tekrar

```sh
cd /home/ilkergalipatak/harpq-blind.C4RI7z/link-src
PYTHONPATH=src python3 scripts/audit_dense_links.py \
  --root /home/ilkergalipatak/harpq-budget.RfLvEi \
  --envelope /home/ilkergalipatak/harpq-upper-test.IIZMMv/envelope.json \
  --out /tmp/YENI-dense-links.json
```

Kod `61b0334`; kaynak rapor SHA-256
`dd4fd5aca5120e9576c1c07c13423e0ccae1c01d2a613e0777eeb05175c1cf9e`.
Ubuntu çıktısı `harpq-blind.C4RI7z/four-token-links.json`, SHA-256
`991c432df63cc8a1f2ed2a3474148fc42423e3d1f0ddc1953fdbb144d29910fe`.
GPU’ya yeni iş gönderilmez. Soğuk uzun-yanıt denetimi
`scripts/audit_blind_links.py` ile tamamlanmış `proof/timing.json` üzerinde
ayrıca çalıştırılır; dört-token sayıları onun yerine geçmez.

## Altı kör istemde soğuk 32-token sınırı

Gerçek [36 koşuluk zamanlama](BLIND_DENSE.md) ve tüm native dosya
makbuzlarıyla her istemin ortak uzunluğu 32 bulundu. Altı **ayrı** isteğin
taşıma alt sınırları toplandı; bunlar çalıştırma süresi değildir.

| RAM | Seri fiziksel alt sınır | Doğrulamalı fiziksel alt sınır | Ölçülen Q4_K_M toplamı |
|---|---:|---:|---:|
| 2 GiB | 80,966 s | 65,098 s | 240,588 s |
| 4 GiB | 99,999 s | 79,759 s | 28,905 s |

Dar zarf için fiziksel sınır rakibe yetişmeyi dışlamıyor; bir hızlanma
öngörüsü değil. Geniş zarfta **6/6** istem için doğrulamalı yolun
iyimser taşıma sınırı dahi rakibin gerçek bitişinden uzun. Toplamda Q4
süresine sığmak için doğrulamalı yolun 638,073 GB hizalı SSD talebinin
en az **%63,76** azalması gerekir (8 GB/s ham tavan, sıfır ek maliyet).
Bu, yalnız dört tokenın sıcak aralığından çıkarılmış bir varsayım değil.
Ubuntu `blind-links.json`: `186c386d30cabf6da89c645ee68f8bf93c7a06cf1cbfa4567299470b8532454b`.
