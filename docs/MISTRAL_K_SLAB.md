# Mistral ilk token: yalnız istenen çerçevede okuma ile SHA örtüşmesi

**Sonuç: 2 MiB dilimleme varsayılan olmayacak.** Örtüşme ölçüldü ve
aynı dilimleri sırayla işleyen kontrolü hızlandırdı. Ancak asıl rakip
olan mevcut tek-okuma/paralel-SHA yoluna göre ilk token iki host
bütçesinde de biraz daha geç geldi. Yeni llama.cpp karşılaştırmasına
veya başka bir model ailesine geçme koşulu oluşmadı.

## Ölçümden önce sabitlenen protokol

Ölçüm öncesi karar: her host bütçesi (2/4 GiB) ayrı. Çerçeve başına
tek doğrudan okuma ve paralel gövde/çerçeve SHA güncel kontrol.
İki aday aynı dosyayı aynı mevcut hizalı tam-çerçeve çalışma alanının
ayrı **2 MiB** dilimlerine okur. İki SHA bağlamında sıra korunur.
Beklemeli kontrolde önceki iki hash biter, sonra sıradaki dilim okunur;
örtüşmelide bir sonraki ayrık dilim okunurken önceki dilim hash edilir.
Başka çerçeve/model parçası önden getirilmez. Yeni kalıcı ağırlık yok.
CRC32C, kimlik, üst aşama bağı, sıfır dolgu, manifest SHA, sıcak tekrar
kanıtları ve doğrulamadan önce modelin baytlara erişememesi değişmez.

GPU 0, sabit Mistral-7B-v0.1 HQKA0001 tam K öneği, batch 1, 16 giriş
sekiz seçim; satır 1 kendi, satır 3 ortak geçmiş; iki ters sıra, her
süreçte soğuk guest model sayfaları ve sıfır swap. Toplam 24 yeni
süreç. Ana kıyas örtüşmeli / tek-okuma kontrolü: dört ilk-token çiftinin
hepsi hızlı, ortalamada ≥%10 TTFT düşüşü, sıcak ortalama/p95 oranı
≤1,05, tüm süreç zirveleri bütçe içinde. Beklemeli / örtüşmeli yalnız
mekanizma kontrolü. OOM/eksik eşleşme için zaman atama yok. Sekiz
tam skor satırı, tokenlar, KV, GPU tahsisleri, yerleşim, dosya/H2D
baytları ve ilk/sıcak doğrulama muhasebesi sabit referansla aynı olmalı.
Beklemelide hash ile bloklayan okuma çağrısının kesişimi sıfır olmalı.
Bu, işletim sistemi çağrısı ile CPU hash aralığının kesişimidir;
SSD'nin içindeki DMA süresi ya da TTFT tasarrufu değildir. Eşiği
geçmeyen okuyucu varsayılan yapılmaz ve dış kontrole terfi etmez.

## Sonuçlar: aynı istek, aynı hesap

| Host sınırı | İlk token: mevcut / beklemeli / örtüşmeli | Örtüşmeli − mevcut | Mevcuda karşı hızlı çift |
|---|---:|---:|---:|
| 2 GiB | 7,403 / 8,364 / 7,481 s | +77,8 ms (+%1,05) | 1/4 |
| 4 GiB | 7,944 / 8,981 / 8,037 s | +93,0 ms (+%1,17) | 1/4 |

Beklemeli dilimlere karşı örtüşmeli ilk token iki bütçede de 4/4 çiftte
hızlandı (−%10,56 ve −%10,51). İlk forward: mevcut / beklemeli /
örtüşmeli 2 GiB'de 4,363 / 5,291 / 4,392 s; 4 GiB'de 4,869 / 5,852 /
4,941 s. Soğuk projeksiyonlar için 480 tek dosya okuması yerine 2.288
dilim okundu. Örtüşmelide çağrıların toplam süresi ortalama 1,053 /
1,080 s; CPU hash işçilerinden en az biriyle çakışan kısmı 0,754 /
0,771 s. Beklemelide kesişim tam sıfır. Örtüşme kendi kontrolüne göre
işe yarasa da değiştirdiği tam-çerçeve uygulamasından daha hızlı değil.
Eski yol zaten gövdeyi kopyalama/CRC ile SHA işlerinin bir kısmını
paralel yapıyor; sonuç yalnızca sistem çağrısı sayısına atfedilemez.

Sıcak ortalama/p95 mevcut → örtüşmeli: 2 GiB'de 763,01/789,14 →
764,87/788,22 ms; 4 GiB'de 124,61/198,60 → 126,20/201,77 ms.
Sıcak algoritma değişmedi. Soğuk projeksiyon dosya faturası her kolda
4.187.357.184 B, projeksiyon H2D 4.185.391.104 B. Tüm kolların her
sıcak adımında istemci guest okuması 2 GiB'de 1.916.223.488 B, 4 GiB'de
0 B; bu fiziksel NAND sayacı değil. Süreç grubu zirveleri 2 GiB'de
en çok 2.048 MiB, 4 GiB'de en çok 4.024,78 MiB. 24/24 istek tamamlandı,
OOM, swap, erken EOS yok. Her kolda GPU'daki aktif KV ve önceki
sertifikalı isteğin **8 × 32.000 skorunun ham dosya özeti**, tokenları,
dosya sırası, H2D ve GPU bellek sayaçları aynı. Yeni bir dil-kalitesi
deneyi veya toplam istemci VRAM tavanının kanıtı değil.

## Kanıtı yeniden üretme

RTX 4090 fiziksel GPU 0, Threadripper PRO 9955WX, Windows sürücüsü
610.88, WSL2 Ubuntu/ext4, Torch 2.7.1+cu126; CUDA 12.9, SM89.
Ek ısınma yok. Sekiz seçimlik eşlenmiş deneyde her bütçe ve yol için
dört süreç, her süreçte yedi sıcak aralık. WSL'deki iki BF16 kaynak
shard'ı ölçümden **sonra** yeniden SHA-256 ile doğrulandı (toplam
14.483.498.040 B; revizyon ve iki özet `src/harpq/mistral_spec.py`).
Ağırlık indirilmedi. İstemci yalnız doğrulanmış özel HQKA0001 paketlerini
gördü; bu orijinal 2+2+2+2 kuantizer için hız/kalite üstünlüğü değil.

Kaynak sürümü `2a85252`. WSL'de yeni deney dizininde önceki sabit
expand/host ikilileri ve aynı özel fixture ile `scripts/launch_k_host.py
--slab-parent "$r/kshaexpand.YLA3z1"`. Mac'te yalnız kayıtlardan:

```sh
PYTHONPATH=src:scripts python scripts/audit_k_slab.py build/kslab-al8PEF \
  build/kshaexpand-YLA3z1 build/ktransfer-RIqH5J \
  build/kanchor-Zb7skB/packs/manifest.json
```

WSL ve Mac denetim SHA-256: `c171ba56a43f251f814de000a2666b6bb03534792480b8d20d444fb65a6302d2`.
WSL 823/823 test; Mac Python 801 geçti, 22 açık platform atlaması;
native CTest 13 geçti, 20 platform atlaması. Büyük ham dosyalar Git'te değil.
Sıradaki teşhis: mevcut tam-çerçeve yolu sabitken ilk forward'da
doğrulanmış değişmez gövdeyi ikinci kez CPU dizisine kopyalama ile
eşzamanlı GPU yükleme maliyetini **ayrı** ölç. Bu turdaki gözlenen
4,185 GB H2D, o kopyayı kaldırmanın ne kadar süre kazandıracağını
söylemez. Süresi maddi değilse yeni bir taşıma yolu geliştirme.
