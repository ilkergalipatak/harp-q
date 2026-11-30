# Mistral’de paketli çıkış katmanı: gerçek istek, iki host bütçesi

Bu çalışmada sözcük dağarcığı küçültülmedi. Decode’daki 4.096 elemanlı
tek gizli vektör, GPU’da zaten yerleşik olan gerçek 32.000 × 4.096 Q6_K
çıkış paketleriyle tek bir CUDA çağrısında çarpılıyor. Eski yol aynı
32.000 skoru 128’er satırlık 250 grupta ağırlıkları açarak hesaplıyordu.
Önceki [yalıtılmış 82,07 → 0,423 ms ölçümü](MISTRAL_K_HOST.md) bu
değişikliği sınamanın nedenidir; tam istek hızlanması olarak kullanılmaz.

## Hangi karşılaştırma neyi sınar?

- **A – GPU:** Aynı iki tamponla ağırlığı GPU’ya taşı, eski çıkış yolunu kullan.
- **B – düzeltilmiş CPU:** RAM’de bulunan FFN’leri iki terimli Q8 aktivasyonu
  ile CPU’da hesapla; diğer bütün işler ve çıkış A ile aynı.
- **C – düzeltilmiş CPU + tek çağrı:** Ağırlık yerleşimi ve FFN hesabı B ile
  aynı. Yalnız tek tokenın çıkış çarpımı değişir. Embedding ve çok-tokenlı
  prefill eski yolu kullanır. İlk forward’da gereken ağırlıklar diskten sırayla
  okunur ve doğrulanır; aktif KV bütün kollarda GPU’da kalır.

Birincil karşılaştırma **C/B**; **B/A** CPU katkısının diğer girdilerde
tekrarı, **C/A** birlikte sonuç. Yalnız GPU’daki yeni çıkış yolunu ayrı
ölçmediğimiz için bu üç koldan iki değişkenin etkileşim katsayısı çıkarılmaz.
K ve ağırlık kodları sabit: bu deney yeni bir kuantizerin PPL üstünlüğünü
değil, gerçek zamanlı yürütmeyi sınar.

Önceden sabit seçim: önceki CPU seçimine girmeyen iki geliştirme penceresi
(WikiText train satır 1, kendi greedy geçmişi; Shakespeare satır 3, ortak
metin geçmişi). Bunlar araştırmanın tamamına kör yeni bir korpus değildir.
16 gerçek girdi, sekiz seçim, ilk token dahil TTFT ve sonraki yedi gerçek
varış aralığı. İki ters sıra × iki metin × üç kol × iki bütçe = 24 yeni
istemci. Her eşleştirmede ortalama düşüş ve bütçe başına toplu ortalamada
en az %10 düşüş hız eşiğidir. Aynı argmax ve **her skorda**
`abs(Δ) ≤ .002 + .002 × abs(referans)` gerekir. Bütün GPU referansına ek
olarak C ve B’yi doğrudan karşılaştır. Ortak geçmişte gerçek sonraki
tokenların NLL’sini ayrıca hesapla; serbest üretimi metne göre puanlama.
İki tekrar iki yeni bağımsız metin demek değildir.

Fiziksel RTX 4090 GPU 0, AMD Threadripper PRO 9955WX, WSL2 Linux 6.6.87.2,
ext4, 610.88 sürücü, PyTorch 2.7.1+cu126, sm_89 K çekirdeği. Batch 1,
TF32 kapalı, ek ısınma yok. 2 veya 4 GiB host cgroup, swap sıfır.
Zamanı model değil stdout tüketicisi tutar. Saat başlamadan yalnız deneye
ait tek-bağlantılı dosyalar guest cache’ten düşürülür ve her sayfanın
yerleşik olmadığı `mincore` ile doğrulanır. Saat süreç açılışı, model
kurulumu ve prefill’i içerir. Kaynak safetensors, GGUF veya başka
koşunun skorları paket istemcisine görünmez. Warm `read_bytes`, dosya
faturası ve H2D ayrı niceliklerdir; fiziksel NAND okuması ölçülmedi.

## Tam modelde başlık katkısı

Aşağıdaki hücreler ms/token (sıcak ortalama / p50 / p95). Her bütçe ve
kol için dört yeni süreç, 28 canlı aralık.

| Host | A: yalnız GPU | B: CPU + eski çıkış | C: CPU + tek çağrı |
|---|---:|---:|---:|
| 2 GiB | 961,56 / 935,67 / 1058,47 | 972,68 / 965,00 / 1019,97 | **874,21 / 866,93 / 924,04** |
| 4 GiB | 363,22 / 329,70 / 550,49 | 273,91 / 236,03 / 478,48 | **209,67 / 158,06 / 391,64** |

- **2 GiB:** Başlık tek başına ortalamayı **%10,12** düşürdü; dört çiftte
  de daha hızlı. CPU yerleşimi tek başına %1,16 yavaş, dört çiftin hepsini
  kaybetti. Birleşik C/A %9,08 daha hızlı ama önceden konan %10 eşiğini
  **geçmedi**. İlk token A/B/C: 12,27 / 12,27 / 12,28 s.
- **4 GiB:** Başlığın katkısı **%23,45**, CPU katkısı %24,59, birleşik
  iyileşme %42,28. Üç karşılaştırmada da dörtte dört. İlk token
  12,70 / 12,90 / 13,01 s. Optimizasyon prefill’i değiştirmedi;
  başlangıç için bir hızlanma iddiası yok.

Her iki bütçede C ile B arasındaki en büyük skor farkı sırasıyla
0,00000286 / 0,00000381. C ile arşivdeki yalnız-GPU tam skorlar arasında
en büyük fark 0,000221 / 0,001161; tolerans dışı skor veya farklı seçim
yok. Her istekte C, yedi decode’da yedi kez çekirdeğe girdi. Yalnız
prefill’de 32.000 çıkış satırı açıldı; lookup hiç fused GEMV çalıştırmadı.
Ortak metindeki sekiz gerçek hedefte C NLL (nat/token) 2/4 GiB için
3,558408 / 3,558363; aynı sekiz hedef için arşivlenmiş llama.cpp
3,538408. Bu **bir metin penceresi**; %1 PPL eşdeğerliğini sınamaz.

| Sıcak tek token, C kolu | 2 GiB | 4 GiB |
|---|---:|---:|
| 224 zorunlu projeksiyondan CPU’da hesaplanan | 16 | 55 |
| Doğrudan model dosyası (B) | 1.916.223.488 | 0 |
| GPU’ya giden projeksiyon ağırlığı (B) | 2.310.537.216 | 772.276.224 |
| FFN aktivasyonu: GPU→CPU / CPU→GPU (B) | 425.984 / 753.664 | 1.925.120 / 2.129.920 |

B ve C’de model dosyası, aktivasyon ve ağırlık baytları aynı. Bu,
başlıktaki kazancın disk okuması azaldığı için oluşmadığını ayırt eder.
Yalnız GPU ve tek-çağrı başlığını (D) burada ölçmedik. Özellikle 2 GiB’de
CPU kararının tek-çağrı başlığı kullanılırken tersine döneceği **bu üç
koldan** çıkarılamaz.

## Aynı kullanıcı saatinde llama.cpp

Skor eşliği geçince **her iki bütçede de aynı C sürümünü** sabit tuttuk.
İkinci seri 16 yeni süreç: aynı iki istek, iki ters sıra, iki bütçe,
C ve aynı checkpoint’in b6000 llama.cpp Q4_K_M kontrolü (14/33 GPU
katmanı, sekiz CPU iş parçacığı). Her koşuda model dosyaları yine
özel ve guest-cache-cold. Tüketici, hazır ve token satırlarının her
birinin alım saatini aldıktan sonra **gerçek çocuk PID** için Linux
`/proc/PID/io` içindeki `read_bytes` değerini örnekledi. Aşağıdaki
okuma ilk token sonrasındaki yedi aralığın ortalaması; başlangıç
dosya okumasını içermez. Önden okuma komşu aralığa kayabilir.

| Host / motor | Sıcak ort. / p50 / p95 (ms) | İlk token (s) | Sıcak süreç okuması (B/token) |
|---|---:|---:|---:|
| 2 GiB / HARP-Q | **876,35** / 865,08 / 933,72 | 12,35 | **1.916.223.488** |
| 2 GiB / llama.cpp | 907,85 / 898,79 / 1017,27 | **4,98** | 2.443.132.050 |
| 4 GiB / HARP-Q | 212,42 / 161,24 / 397,17 | 12,99 | 0 |
| 4 GiB / llama.cpp | **55,55** / 54,13 / 61,52 | **4,75** | 59.392 |

**2 GiB:** %21,57 daha az süreç okuması; sıcak ortalama %3,47 düşük.
Dört çiftte iyileşme +%7,50 / −%0,63 / +%6,29 / +%0,20. P95 de düşük,
ancak bir çift kayıp, dörtte dört ve %10 hız eşiği yok. İlk token 2,48
kat geç. İki motorda da en yüksek host zirvesi tam 2.147.483.648 B.
**4 GiB:** iki motor da sıcak ağırlık okumalarını fiilen ortadan
kaldırıyor. HARP-Q’nun sıcak ortalaması llama.cpp’nin **3,82 katı**;
dört çiftin tamamı kayıp. İlk token 2,74 kat geç. Zirveler sırasıyla
4.205.912.064 ve 4.294.967.296 B. 16’sında da swap, OOM ve ölçülen
tavan aşımı sıfır. Her istek kendi bağımsız referansındaki sekiz
seçimi yaptı; bu iki metinde iki motorun seçimleri de aynı.

**Araştırma kararı:** Okuma tasarrufu en dar bellek zarfında gerçek,
ancak [iki bütçede sistem ve kalite geçişi](CROSS_FAMILY_DECISION.md)
yok. WSL toplam fiziksel istemci VRAM’ini de kanıtlayamıyor; eski
native Ubuntu bu turda SSH zaman aşımı verdi. Sonucu eşit VRAM’li hız
üstünlüğü olarak sunma, yeni modele geçme. 2 GiB’de mevcut dış ortalamanın
%10 altı 817,06 ms; adayın o hedefe yaklaşık **59,29 ms/token** daha
inmesi gerek. Önce doğrulanmış 58 zorunlu disk demetinin ne kadarında
hesabın gerçekten beklediğini, bunun içindeki okuma ve bütünlük işini
ayrı ölç. Bütünlük kontrolünü kaldırma. 4 GiB’de dosya I/O’sunu
hızlandırmak bu farkı kapatmaz: 772.276.224 B kalan ağırlık aktarımının
tamamı attention; 15 blokta üç FFN de RAM’de. Ortak girdili projeksiyonları
gruplamak ancak gerçek baştan sona saatle gösterilirse çözüm sayılır.
Soğuk başlangıç ayrıca üzerinde çalışılması gereken bağımsız bir kayıp.

## Kanıt ve yeniden denetim

Mevcut iki Mistral shard’ı kullanıldı, yeni indirme yok. WSL çalışma
dizini `$r/khead.gXcQiS`; aynı dizinde `src` iç çalışma,
`wire-src` dış karşılaştırma kaynakları. Ham küçük kayıtların Mac
kopyası `build/khead-gXcQiS`. Başlangıç: `launch_k_host.py --heads`;
birincil SHA ile `launch_k_wire.py --head-fixture ... --host ...`.
CPU kütüphanesi ve model kaynağı [önceki raporla](MISTRAL_K_HOST.md) aynı.

```sh
export PYTHONPATH=src:scripts
z=build/khead-gXcQiS
x=build/ktransfer-RIqH5J
q=build/krequests-qsSTeu
m=build/kanchor-Zb7skB/packs/manifest.json
cpu=d6d52f8c1e0cd06bd35d7a759730bfc7576b0dc23233edec98b5c160a76d2076
primary=ed81a8c873c8348a0870690d5baf33225df3eb23103e9268f7e573a090dc7034
fixture=7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57
python scripts/audit_k_host.py "$z" "$x" "$q" "$m" "$cpu" --heads
python scripts/audit_k_wire.py "$z" "$q" "$m" "$primary" "$fixture" --head-fixture "$x"
```

İlk denetim SHA’sı yukarıdaki `primary`; dış denetim
`8acdde95ccfa7c4e208cf619812ae31823820b53bb6580fa6ce94b93714bfc1a`.
İkisi de WSL ve Mac’te aynı. İlk seride 24 ayrı cgroup; ters sıra
tekrarlarında 12/12 tam skor dosyası aynı. Linux’ta 752 Python testi
geçti; Mac’te 738 geçti, 14 platform atlaması. Mac CTest: 13 geçti,
20 platform atlaması. Git’e model, özel dosya kopyası veya ham skor konmadı.
