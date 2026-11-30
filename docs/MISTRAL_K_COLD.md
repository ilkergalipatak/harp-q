# Mistral-7B: ilk token süresi nerede harcanıyor?

Soğuk istekte ilk token, istemci süreci başlatıldıktan sonra tüketicide ilk
token satırının görülmesine kadar ölçüldü. Aynı iki geliştirme metni
([önceki yerleşim](MISTRAL_K_PLACEMENT.md)), batch 1, 16 giriş ID'si,
8 seçim; bir kendi geçmişi ve bir ortak geçmiş. Her istek yeni süreç,
paketler WSL ext4 üzerinde, dosya sayfalarının guest cache'inde olmadığı
önceden doğrulanmış. GPU 0 RTX 4090, Windows 610.88, WSL2, PyTorch
2.7.1+cu126. TF32 kapalı. 2/4 GiB tüm süreç grubu RAM limiti, swap sıfır.
Bu, fiziksel NVMe cache'ini boşaltmaz; WSL'de eşit toplam istemci VRAM
tavanı kanıtlanmadı. Başka model veya shard indirilmedi.

Burada test edilen yol, üretim Q4_K_M kodlarını kayıpsız kademeli
paketlere ayıran araştırma kontrolüdür (HQKA0001); HARP-Q'nun özgün
2+2+2+2 kuantizerinin daha iyi dil kalitesi sağladığını göstermez.

## Dört ayrı profil isteği

| İstek başına ortalama | 2 GiB | 4 GiB |
|---|---:|---:|
| İlk token (s) | 12,471 | 12,750 |
| Başlatma → hazır (s) | 3,292 | 3,120 |
| İlk forward (s) | 9,178 | 9,630 |
| Projeksiyon dosyalarını aç/oku/kapat (s) | 0,799 | 0,793 |
| Gövdeyi değişmez belleğe kopyala (s) | 0,528 | 0,882 |
| Gövde SHA-256 (s) | 1,615 | 1,614 |
| CRC32C (s) | 0,302 | 0,302 |
| Başlık dâhil hizalı çerçeve SHA-256 (s) | 1,599 | 1,601 |
| Tekrar okuma için parça doğrulama özetlerini oluştur (s) | 0,270 | 0 |

Son altı satır ilk forward'ın içindedir. 224 zorunlu projeksiyon, 480
sıralı çerçeve, **4.187.357.184** hizalı bayt: iki bütçede de aynı.
Gömme, norm ve çıktı başlığı bu bayt dökümünde değil, uçtan uca saatte
var. Gövde ve tüm çerçeve ayrı doğrulama taahhütleri; toplam 3,21 s
seri CPU hizmeti. Bu süreleri eşzamanlı çalışan bir yolda toplayıp
aynı miktarda hızlanma beklemek doğru olmaz.

## Süre karşılaştırmaları için önceden belirlenen kural

Her bütçede iki metin × ters sıralı iki tekrar = dört eşlenik istek.
Birincil aday, gövde ve çerçeve SHA işlerini paralelleştirirken bu
ilk forward'ın sıradaki zorunlu projeksiyonlarını önden okur. Diğer
kollar seri kontrol, yalnız paralel SHA ve yalnız önden okumadır.
Okuyucunun aynı scratch belleğini yeniden kullanmasından önce bütün
doğrulama işleri bitmelidir. Önden okuma bir işçiyle en fazla iki
zorunlu projeksiyonun paket dizisini bekletir; gelecek token veya tüm
model yüklenmez.

Birincil iç eşik: her bütçede dört ilk-token çiftinin hepsi hızlanmalı,
ortalama TTFT en az %10 düşmeli; sıcak ortalama ve p95 en fazla %5
kötüleşebilir. Skor dosyası, tokenlar, paket sırası/baytları, yerleşim
ve KV referansla aynı kalmalı. OOM gerçek başarısızlıktır; kayıp isteğe
süre atanmıyor ve yalnız başarılı isteklerin ortalaması aday sonucu değil.

Bağımsız CUDA deneyinde tek değişken, çok tokenlı girişin bir projeksiyonunu
açma yöntemidir: 128 satırlık PyTorch parçaları yerine bütün *o projeksiyon*
için bir CUDA kernel'i. Sonraki matris çarpımı, dosya doğrulaması, cache
yerleşimi ve tek tokenlı hesap aynı. Aynı dört çift, aynı eşikler, seri
doğrulamalı kontrol; önceki dört kollu deneyin sonuçlarına karıştırılmaz.

CUDA 12.9.86, G++ 12.4.0, SM89 Release:

```sh
cmake -S . -B build/k-expand -DHARPQ_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHARPQ_ENABLE_IO_URING=OFF -DBUILD_TESTING=OFF
cmake --build build/k-expand --target harpq_k_expand
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
HARPQ_K_EXPAND_LIB="$PWD/build/k-expand/native/cuda/libharpq_k_expand.so" \
  PYTHONPATH=src:scripts python -m unittest discover -s tests -p test_k_expand_device.py
```

Bu hedef yalnız hesap kütüphanesidir; io_uring hakkında bir test değildir.
Model istemcisi aynı hizalı doğrudan okuyucuyu kullanır. Ölçümde kullanılan
ikili SHA-256 `a9a211ee34d62278c3911ea9cb9f327226fd79d1697466fc71dd698eb0e6bc17`.
GPU testinde Q4_K iki, Q6_K üç önek için orijinal GGML baytlarından
hesaplanan NumPy FP32 matrisleriyle bit bit eşleşti (256×768, farklı CUDA
stream'i). Bu kontrol tek başına tam modelde süre veya kalite sonucu değildir.

## İlk okuma: 32 koşunun tamamı

Her hücre dört taze istek. Süreler istek başına ortalama ilk token / sıcak
tokenların toplu ortalaması / sıcak p95. Eksik hücrelerden hız hesaplanmadı.

| İlk okuma | 2 GiB: ilk (s) / sıcak / p95 (ms) | 4 GiB: ilk (s) / sıcak / p95 (ms) |
|---|---:|---:|
| Seri kontrol | 12,58 / 798,3 / 865,6 | 12,79 / 158,4 / 270,6 |
| Yalnız paralel SHA | 10,44 / 765,0 / 797,1 | 10,77 / 154,1 / 256,8 |
| Yalnız önden okuma | 2/4 OOM | 9,72 / 134,4 / 225,1 |
| Paralel SHA + önden okuma (birincil) | **4/4 OOM** | **9,02 / 130,2 / 208,2** |

4 GiB'de birincil TTFT kazancı **%29,50**, dört çiftte %27,24–31,24;
2 GiB'de bu aday hiç tamamlanmadı. Dolayısıyla tek birleşik aday iki
bütçede geçmedi. Paralel SHA tek başına 2 GiB'de %17,01, 4 GiB'de %15,77
TTFT kazandı (iki bütçede 4/4). Bu ikincil ayrıştırmayı birincil sonuçla
değiştirmiyoruz. Başarıyla biten 26 istekte skor dosyaları ve her adımın
paket/yerleşim kayıtları **aynı bütçe ve geçmişteki** önceki referansla aynı;
bu BF16 eşliği değildir. Sıcak adımın süreç okuması
2 GiB'de 1.916.223.488 B, 4 GiB'de sıfır. Dolayısıyla 4 GiB'deki sıcak
zaman farkını daha az SSD okumasına atfetmek mümkün değil.

İlk OOM çalıştırıcıyı durdurdu. Birim günlüğü doğru komut, etiket ve
`oom-kill` sonucuyla eşleştirildi; tamamlanan iki istek ya da başarısız
üçüncü istek tekrarlanmadı. Devam sırasında bir kapsam adı mevcut güvenlik
kontrolünden **model başlamadan önce** geçemedi (stream yok, packet boş).
Bu kayıt da saklandı. Kapsam ön eki düzeltildi, bellek limiti ve çalıştırma
sırası korunarak kalan 29 gerçek istek tamamlandı veya OOM olarak kaydedildi.
Toplam altı OOM, her biri ayrı systemd birimiyle doğrulandı.

## Yalnız GPU açılımını değiştiren 16 istek

| Host sınırı | İlk token: kontrol → CUDA | Dört çiftte kazanç | Sıcak ortalama (ms) | Sıcak p95 (ms) |
|---|---:|---:|---:|---:|
| 2 GiB | 12,172 → 9,320 s (**%23,43**) | %21,23–25,38 | 791,40 → 774,35 | 836,39 → 808,28 |
| 4 GiB | 12,783 → 9,688 s (**%24,22**) | %22,59–26,54 | 172,79 → 151,61 | 272,79 → 237,92 |

İlk forward ortalaması 2 GiB'de 9,117 → 6,239 s, 4 GiB'de
9,698 → 6,631 s. İlk token iyileşmesi sürecin daha hızlı başlamasından
değil, modelin ilk hesabından geliyor. Her iki bütçe de önceden belirlenen
iç eşiği geçti, OOM yok. Sekiz aday isteğinin her birinde 224 açılımın
tamamı ilk adımda ve sonraki yedi adımda sıfır: tüm modeli açıp tutan
bir yol değil. Burada karşılaştırılan iki yol da **HARP** uygulamasıdır.
Sekiz tokenın skor dosyası aynı bütçedeki dondurulmuş referansla bit
bit aynı. Paket sırası, okuma, taşınan ağırlıklar ve KV de değişmedi.
Sıcak adımın kernel'i aynı; sıcak farkı yeni bir decode kernel'inin
kazancı diye yorumlamıyoruz.

## Aynı CUDA sürümü vs llama.cpp b6000 Q4_K_M

16 **ayrı** taze istemci. Çiftler içinde metin, geçmiş, hard RAM ve sıfır
swap aynı. llama.cpp hibrit 14/33 katman GPU'da. HARP kolunda yalnız
yukarıda sınanmış CUDA açılımı var; paralel SHA veya soğuk önden okuma
yok. Saat doğrudan tokenı tüketen süreçte. Her motor kendi dondurulmuş
sekiz seçimlik referansını üretti. Ek ısınma yok, ilk tokenden sonraki
yedi aralık her isteğin sıcak örnekleri. Tabloda değerler **HARP / llama.cpp**.

| Host RAM | İlk token (s) | Sıcak ortalama (ms) | Sıcak p50 / p95 (ms; HARP → llama.cpp) | Süreç okuması / sıcak token |
|---|---:|---:|---|---:|
| 2 GiB | 9,49 / 4,95 | **779,66 / 896,54** | 774,15 / 823,86 → 899,99 / 980,10 | 1,916 / 2,443 GB |
| 4 GiB | 9,96 / 4,73 | **150,53 / 56,55** | 126,74 / 250,69 → 55,08 / 63,17 | 0 / 59.392 B |

2 GiB'de dört çiftte de sıcak kazanç, ortalama **%13,04**; süreç okuması
%21,55 daha az. İlk token hâlâ 1,92 kat süre aldı. 4 GiB'de dört çiftte
de sıcak kayıp, ortalama **2,66 kat** süre, ilk token 2,11 kat. İki
motorun da 4 GiB sıcak medyan okuması sıfır. Sınıra sığmayan dış istek
yok. WSL süreç okuma sayacı fiziksel NAND baytı değildir. İki geliştirme
metni ve eşitlenemeyen toplam VRAM ile genellenebilirlik, dil kalitesi
veya yayın için üstünlük sonucuna varılamaz. **Mistral geçiş kuralı
karşılanmadı; yeni aileye geçilmiyor.**

**4 GiB için sıradaki ayrıştırma.** Önceki [yerleşim
kaydındaki](MISTRAL_K_PLACEMENT.md) 28 sıcak adımın her birinde 80 RAM
FFN çağrısı var. Çağrıların toplam senkron duvar süreleri adım başına
GPU→host girişte 24,46 ms, host çarpımında 66,22 ms, geri dönüşte
23,71 ms. Giriş süresi bekleyen GPU işini de içerebilir; saf PCIe süresi
değil. 26 blokta gate/up zaten aynı normalize aktivasyonu kullanıyor.
Ayrı bir deneyde bu girişi bir kez taşıyıp dönüştürmek ile iki çarpımın
maliyetini ayırmak, aynı kullanıcı saatini ve skorları koruyarak ölçmek
gerekir. Bu bir kazanç tahmini değil.

## Denetimi yeniden çalıştırma

```sh
export PYTHONPATH=src:scripts
python scripts/audit_k_cold.py build/kcold-Tj95k4 build/kwindow-Ofpsxu \
  build/kplace-D07IQj build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json --profile
python scripts/audit_k_cold.py build/kcoldtime-2uVCFv build/kwindow-Ofpsxu \
  build/kplace-D07IQj build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json
expand=a9a211ee34d62278c3911ea9cb9f327226fd79d1697466fc71dd698eb0e6bc17
python scripts/audit_k_cold.py build/kexpand-8uVLIW build/kwindow-Ofpsxu \
  build/kplace-D07IQj build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json --expand-sha "$expand"
primary=7ef618df41740016b70a3d25b5ed0a72d4c03eeed17aab1a49987819ee32ed6e
seal=7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57
python scripts/audit_k_wire.py build/kexpand-8uVLIW build/krequests-qsSTeu \
  build/kanchor-Zb7skB/packs/manifest.json "$primary" "$seal" --head-fixture build/ktransfer-RIqH5J --expand-sha "$expand"
```

WSL ve Mac'teki profil denetimi SHA-256:
`350bb333f8382246972598593aa4a2427a3616fece83e2f2480a4e46840f37bd`.
Zamanlama denetimi iki makinede de
`59d7ee6ce5b56c30d5996dd08cefb3649d9cd520792327dca433bbc4454086d6`.
Yalnız CUDA açılımı denetimi iki makinede de
`7ef618df41740016b70a3d25b5ed0a72d4c03eeed17aab1a49987819ee32ed6e`.
Dış denetim iki makinede de
`c68531421f696f753d435a476dd189b428e99b699c6ddf2e694c566a970ec677`.
WSL GPU 0: 775/775 Python testi geçti. Mac: 758 geçti, 17 platform
atlaması; CTest: 13 geçti, 20 platform atlaması. GPU 0 üzerinde zamanlama
ile doğruluk testleri çakıştırılmadı.
Ham çıktılar Git dışında. [Model ailesi geçiş kuralı](CROSS_FAMILY_DECISION.md)
bu geliştirme panelinden ayrı.
