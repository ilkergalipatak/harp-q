# Mistral: ilk 16 tokenın GPU açılım ve çarpım maliyeti

Ön kayıt. Tam K ve HQAT ilk erişim yolu, yalnız 4 GiB:
[önceki dış kontrol](MISTRAL_K_ATTEST.md). Aynı iki 16-token girdi,
sekiz seçim, tersine çevrilmiş sıra, her kolda dört taze süreç.
Her iki kol aynı doğrudan dosya okumalarını, tabloyu ve soğuk sayfa
kontrollerini kullanır. Aktif KV GPU'da. Yeni model veya shard yok.

Sorular: (1) İlk forward'daki 224 projeksiyonda, talep edilen düzlemler
yüklendikten sonra, FP32 ağırlığa açılım ve 16 vektörle matmul ne kadar
GPU stream zamanı kaplıyor? (2) Aynı koşuda host'ta okuma, doğrulama,
ikinci kopya ve bloklayan yükleme kaçar saniye? (3) Ölçüm ilk-token
gecikmesini değiştiriyor mu? CUDA olayları aynı compute stream'inde,
çağrı sınırlarında; bunlar salt çekirdek aktifliği veya doğrudan
kazanılabilir süre değildir. CPU ve CUDA saatlerini birbirine ekleme.

Kayıt geçerli olmak için her eşte tam skorları, GPU KV'yi, yerleşim ve
veri faturasını korumalı, OOM/swap veya host sınırı aşımı olmamalı.
Ölçümlü/ölçümsüz ortalama TTFT oranı [0,95; 1,05] dışında ise
profil büyüklüğüne dayanarak kernel yatırımı önerme. Yalnız ölçüm
temsil edici ve açılım + matmul süresi kontrol TTFT'sinin en az %10'u
ise fused prefill prototipi öncelik kazanır. Tamamı kaldırılsa bile
önceki dış kontrolde TTFT hedefine kalan 1,982 s farkı tek başına
kapsayıp kapsamadığı ayrı soru. Bu deneye dış motor hız yarışı veya
iki bütçede başarı denmeyecek.

## Ölçüm sonucu

Sekiz soğuk istemci tamamlandı; açık/kapalı ortalama TTFT 7,240/7,281 s
(oran 0,9945). İlk forward 3,948/3,948 s. Ölçümlü dört isteğin her birinde
224 açılım, 224 çarpım ve 480 gerçek çerçeve. **Açılım 120,30 ms,
matmul 46,57 ms**; toplam yalnız kontrol TTFT'sinin %2,29'u.
1.982 ms'lik önceki farka veya %10 yatırım eşiğine ulaşmıyor. Fused
prefill çekirdeği geliştirmeme kararı; burada yeni bir hızlanma yok.

Ölçümlü istekte host duvar saatinde ortalama: dosya okuma 776,69 ms,
doğrulama ve değişmez gövde üretimi 1.633,63 ms, ikinci host kopyası
821,50 ms, bloklayan H2D çağrısı 291,67 ms; bunlar dışında kalan ilk
forward 424,15 ms. GPU aralıklarını bu toplamın üzerine ekleme. Tüm
skorlar (8×32.000), aktif GPU KV, ağırlık yerleşimi ve trafik eşleşti.
RAM zirvesi kontrol/ölçümlü 4.210.741.248/4.222.185.472 B, swap/OOM yok.
Sıcak guest okuma iki kolda sıfır. 4 GiB host sınırı, GPU 0, b6000 K
kodları, TF32 kapalı ve [aynı WSL2/ext4 ortamı](MISTRAL_K_ATTEST.md).
Gerçek istemci VRAM sınırı, dil kalitesi veya orijinal kuantizer hakkında
yeni kanıt değil.

WSL: `$r/kprompt.9qS3FY`. Yeniden denetim:

```sh
PYTHONPATH=src:scripts python scripts/audit_k_prompt.py build/kprompt-9qS3FY \
  build/kattest-OWOR0j build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json
```

Mac ve WSL çıktı SHA-256: `68b6d30dda04bdeadd91bf15b0b29297ccf36e5afdb8d45a8ffc84d05f35397b`.
Kaynak `ab1671c`. WSL 840/840 test; Mac Python 818 geçti, 22 açık
platform atlaması; native CTest 13 geçti, 20 platform atlaması.

## Ayrı deney: doğrulanmış gövdeyi RAM'de yeniden kopyalamadan gönder

Ön kayıt: Yukarıdaki **bu** 4 GiB yolunda ikinci kopya kontrol TTFT'sinin
%11,28'i. Önceki farklı doğrulama yolunda bu oran %8,18'di. Yalnız
uygulamanın ikinci RAM kopyasını kaldır; doğrulanan değişmez Python
`bytes` kaynak olarak yaşarken aynı compute stream'ine H2D kopyala ve
tamamlandığını bekle. Bu, pageable bellek ile GPU arasında fiziksel
“sıfır kopya” iddiası değil. Sıcakta eski yolu geri yükle. İki metin,
ters sıralar, 4+4 yeni istemci. Kontrol de kanıtlı, hiçbir kolda profiler
yok. İlk tokenda dört çiftte dört iyileşme ve ortalamada ≥%10, sıcak
ortalama/p95 oranları ≤1,05, tam skor/yerleşim/aktif KV eşliği ve aynı
bellek sınırı olmadan dış kıyasa taşıma. Bu tek mekanizma bütün
1,982 s farkı açıklayamıyor.

**Sonuç: kopyayı kaldırmak hızlanma getirmedi.** Aynı GPU 0'da 8/8
istek tamamlandı. Yeni kol 480 doğrulanmış gövdedeki 4.185.391.104 B'ı
ayrı bir yazılabilir CPU tensörü oluşturmadan CUDA'ya verdi. Her çağrıda
aynı stream'de kopya tamamlanmadan kaynak bırakılmadı. Yüklü PyTorch
CUDA 12.6 çalışma kitaplığı sabitlendi; NUL içeren gövdeler ve varsayılan
dışı stream ayrıca cihazda bayt bayt doğrulandı.

| 4 GiB, kol başına 4 istek | İlk token | Sıcak ort. / p95 (ms) |
|---|---:|---:|
| Kanıtlı eski aktarım | 7,193 s | 114,78 / 178,13 |
| Değişmez gövdeden doğrudan | 7,441 s | 125,07 / 187,38 |

İlk token ortalama %3,45 yavaş; yalnız 1/4 çift hızlı. Sıcak ortalama
ve p95 de sınırı geçti. Sıcak aktarım kodu aynı olduğundan bu farkı
tek başına CUDA veya disk gecikmesine bağlamıyoruz. Skor, KV, yerleşim,
okunan dosya ve GPU bellek sayaçları aynı; hiçbir istemci host sınırını
aşmadı. Kopya saatinin ortadan kalkması geri kalan yolun aynı süreceğini
göstermiyor. Eski yol seçili; bu deneysel ikili dış kıyasa çıkmadı.

Kaynak `c18b45b`, WSL `$r/kbody.9PPkik`. Yukarıdaki denetim komutunda
ilk dizin `build/kbody-9PPkik`; ayrıca `--body build/kprompt-9qS3FY` ver.
WSL ve Mac sonucu: `67dc809f44bddc67c4e03321cb0a797c1826b185c4e6eae279abbaceba2133aa`.
WSL 842/842; Mac 819 Python testi geçti, 23 platform atlaması. Yeni model,
format veya varsayılan değişikliği yok.
