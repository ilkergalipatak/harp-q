# Mistral-7B: sıcak tokenda ne kadar disk işi gerçekten bekletiyor?

2 GiB host sınırında **429,25 ms/token** zorunlu paket beklemesi ölçtük.
4 GiB'de bu değer **sıfır**. Aynı quantize ağırlıklar ve aynı GPU ile bu
iki bütçe farklı darboğazlara sahip. [Önceki dış karşılaştırmada](MISTRAL_K_HEAD.md)
2 GiB'de hedef ortalamaya kalan 59,29 ms'yi yalnız dosya baytı sayarak
açıklamak mümkün değildi.

## Ölçüm

Mistral-7B-v0.1, HQKA0001 K-paketleri, tam önek; WSL2/ext4 üzerinde tek
fiziksel RTX 4090 (GPU 0), Threadripper PRO 9955WX, sürücü 610.88,
PyTorch 2.7.1+cu126. Aynı düzeltilmiş RAM-FFN ve GPU çıkış katmanı;
aktif KV GPU'da. 2 veya 4 GiB cgroup (gözlemci dahil), sıfır swap.
Batch 1, 16 girdi, sekiz canlı seçim, ek ısınma yok. WikiText satır 1
kendi greedy geçmişi, Shakespeare satır 3 ortak metin geçmişi.
İki ters sıra = bütçe başına dört taze süreç ve 28 sıcak aralık;
28 bağımsız metin değil. Her süreçten önce özel dosyalar guest cache'ten
çıkarılır ve `mincore` ile doğrulanır. Ağırlık dosyaları değiştirilmez.

| Sıcak token başına ortalama | 2 GiB | 4 GiB |
|---|---:|---:|
| Diskten gereken demet / aşama | 58 / 116 | 0 / 0 |
| Hizalanmış dosya baytı | 1.916.223.488 | 0 |
| Okuma hizmeti / bunun beklemeye düşen kısmı (ms) | 336,63 / **146,67** | 0 / 0 |
| Doğrulama ve gövde hazırlama / bunun beklemeye düşen kısmı (ms) | 362,82 / **279,03** | 0 / 0 |
| Kalan gelecek-sonuç beklemesi (ms) | 3,55 | 0 |
| Toplam paket beklemesi (ms) | **429,25** | **0** |
| Profil açıkken tüketicinin gördüğü sıcak aralık (ms) | 880,90 | 221,02 |

Tek CPU monotonik saatinde her aşamanın aç–oku–kapat ile doğrula–gövdeyi
hazırla aralıklarını, ana thread'in aynı demeti talep etmesi ile geri
dönmesi arasındaki aralıkla kestik. Demet anahtarı, aşama sırası,
fiziksel boyutu ve tekrar doğrulama sayacı aynı token faturasına bağlandı.
Bu süreler NAND hizmet süresi veya saf SHA hızı değil. Tüketicinin
beklemediği iş, GPU'nun o süre boyunca dolu olduğunun kanıtı değildir.
CUDA olaylarında kopya / GEMV / ikisinin kesişimi 2 GiB'de
342,89 / 76,63 / 13,24 ms; 4 GiB'de 67,36 / 26,40 / 7,45 ms.
CUDA olay aralıkları CPU beklemesine **eklenmez**.

İlk forward'da her iki bütçede de 224 blok projeksiyonu, 480 aşama,
4.187.357.184 dosya baytı okundu. Bu projeksiyonların okuma ve doğrulama
süreleri 2 GiB'de 0,82 ve 4,31 s; 4 GiB'de 0,79 ve 4,42 s.
Başlangıç yükünü, embedding'i ve bütün ilk-token gecikmesini bu iki
sayıya mal etmiyoruz. Tüketici TTFT'si 12,32 ve 12,74 s.

## Denenen değişiklik

Kontrol bir blokta bir sonraki zorunlu disk demetini hazırlıyordu. Aday,
yalnız **mevcut** yoğun tokenın bilinen 224 projeksiyonu arasından
zorunlu disk demetlerini sıralıyor. Tek okuyucu ve tek hizalı çalışma
tamponu var. Tüketicideki demete ek olarak en çok iki iş sırada veya
hazır olabilir. İkinci bir tokenın, MoE uzmanının ya da tüm modelin
önceden yüklenmesi söz konusu değil. İki demetin dosya ve bütünlük
işi birbirine paralel değil; tüketimle örtüşme fırsatı artıyor.
İkinci deneyde profil saatleri kapalı. Aynı iki metin, iki ters sıra,
her çiftte iki taze süreç. Önceden konan iç eşik: dört çiftte de düşük
sıcak ortalama, toplu ortalamada en az %10 kazanç, tam skor dosyası ve
trafik eşliği, ölçülen host sınırını aşmama. Bu testin geçilmesi,
ancak aynı adayla dış kontrolü tekrar çalıştırmaya yeterlidir.

| 2 GiB, enstrümantasyonsuz | Blok içinde bir demet | Token içinde iki iş |
|---|---:|---:|
| Sıcak ortalama / p50 / p95 (ms) | 875,91 / 867,89 / 922,99 | 774,11 / 770,37 / 844,45 |
| İlk token (s) | 12,23 | 12,20 |

Ortalama kazanç **%11,62**; dört eşlemede sırasıyla %10,93, %10,33,
%11,63, %13,61. Aynı tam skor dosyaları, sekiz seçim, KV yerleşimi,
okunan dosya baytları ve GPU'ya taşınan ağırlıklar. Penceredeki kazanç
daha az dosya okumaktan gelmiyor. Soğuk prefill değişmedi; ilk tokenın
hızlandığına ilişkin bir iddia yok. Pencere yalnız isteğe bağlı araştırma
yolu; bu deney onu bütün mimariler için varsayılan yapmıyor.

## Dış kontrol: 2 GiB, sıcak kazanç gerçek; ilk token kayıp

İç eşiği geçen sürümü değiştirmeden sekiz yeni süreç açtık. Rakip aynı
checkpoint'in sabit b6000 llama.cpp Q4_K_M sürümü, 14/33 GPU katmanı,
sekiz CPU iş parçacığı. Her iki motorda aynı tüketici saati ve canlı
çocuk PID'sinin `/proc/PID/io` sayacı kullanıldı. Sonuçlar yalnızca bu
iki geliştirme isteği ve bu WSL makinesi için geçerli:

| 2 GiB host, swap yok | HARP-Q, iki iş | llama.cpp |
|---|---:|---:|
| Sıcak ortalama / p50 / p95 (ms/token) | **770,41 / 764,54 / 821,29** | 890,40 / 895,84 / 977,56 |
| İlk token (s) | 12,35 | **4,96** |
| Sıcak süreç okuması (B/token) | **1.916.223.488** | 2.442.743.662 |
| Azami ölçülmüş host belleği (B) | 2.147.483.648 | 2.147.483.648 |

HARP-Q'nun sıcak ortalaması **%13,48 daha düşük**. Dört eşlemede ayrı ayrı
%14,97 / %13,22 / %12,15 / %13,51. Ortalama süreç okuması **%21,55 daha
az**; fiziksel NAND okuması değil. İki motorda da bu isteklerin sekiz
seçimi referansına uydu. HARP-Q'nun eksiksiz skor dosyaları önceki
HARP-Q ile aynı; iki motorun bütün logitlerinin eşit olduğu veya yeni
bir kuantizerin dil kalitesinin üstün olduğu sonucu çıkmaz.

İlk token hâlâ **2,49 kat geç**. 4 GiB için yeni bir rakip karşılaştırması
yapılmadı: sıcak disk işi olmadığından bu müdahalenin hedefi yok.
En son eşlenmiş karşılaştırmada 4 GiB'de 212,42'ye karşı 55,55 ms/token
ile llama.cpp kazanmıştı. WSL altında toplam istemci VRAM'i eşitlenmiş
değil, native Ubuntu SSH bu turda da zaman aşımına uğradı. Bu yüzden
[aile ve yayın eşiği](CROSS_FAMILY_DECISION.md) geçilmedi.

**Sıradaki karar:** 2 GiB adayını sabit tut. 4 GiB'de bir sonraki tek
değişkenli deneyde, gerçekten RAM'deki attention Q/K/V'nin ortak girdisini
bir kez kullanarak ağırlık taşımayı ve CPU/GPU geçişlerini azaltmayı
sına. RoPE öncesi Q/K yerleşimi, canlı skorlar ve eski GPU referansı
korunmalı; yalnız GEMV süresini değil tüketicinin saatini ölç. Soğuk
prefill için ayrı bir deney gerek: ilk-yüklemede tam dosya kimliği ve
parent doğrulamasından ödün vermeden 4,3–4,4 s'lik doğrulama/hazırlık
işini azalt. Bu iki hedefi tek ölçüme karıştırma.

## Yeniden denetim

Kaynak WSL dizinleri `$r/kstall.PESyAx` ve `$r/kwindow.Ofpsxu`.
Ham skorlar, paketler ve model Git'te değil. Mac'teki küçük kayıt
kopyalarıyla aşağıdaki komutlar herhangi bir GPU çalıştırmaz:

```sh
export PYTHONPATH=src:scripts
h=build/khead-gXcQiS
x=build/ktransfer-RIqH5J
m=build/kanchor-Zb7skB/packs/manifest.json
python scripts/audit_k_stall.py build/kstall-PESyAx "$h" "$x" "$m"
python scripts/audit_k_stall.py build/kwindow-Ofpsxu "$h" "$x" "$m" --window
python scripts/audit_k_wire.py build/kwindow-Ofpsxu build/krequests-qsSTeu "$m" \
  fa90995d1c106807f50db25362d7fa949a52c5eb82a2bf14ac2c464bc217046b \
  7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57 --head-fixture "$x" --window
```

Profil denetim SHA-256:
`623256ece556efff47fdb28c541eeaaabac23ad928958450f68001e5d9a66a20`.
İç pencere karşılaştırması:
`fa90995d1c106807f50db25362d7fa949a52c5eb82a2bf14ac2c464bc217046b`.
Dış kontrol: `707dde52814a25fddccc43fb7e90633f64552b348220f72991afd935b76b460a`.
Üçü de Mac ve WSL'de aynı. WSL çalıştırma sırası:
`launch_k_host.py --stalls`, ayrı dizinde `launch_k_host.py --windows`,
iç denetimden sonra `launch_k_wire.py --window --head-fixture … --host …`.
İç deney `src`, dış deney `wire-src`, son testler `check-src` kopyasından.
Linux'ta 760 Python testi geçti. Mac'te 746 geçti, 14 platform testi
gerekçesiyle atlandı; CPU CTest'te 13 geçti, 20 platform testi atlandı.
Bu turda 24 gerçek model istemcisi tamamlandı. Testler GPU zamanlamasıyla
eşzamanlı çalıştırılmadı.
