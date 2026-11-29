# Tam önekte embedding ve çıkış başlığının GPU yerleşimi

## Ölçüm öncesi

Bu deney önceki rank-1 politikasını kullanmaz. Tam HARP-K kontrolünde
aynı GGUF kodlarıyla 32.000×4.096 FP32 embedding ve çıktı matrisi
kalıcı tutulduğunda toplam 1.048.576.000 B gerekir. Alternatif:
her iki matrisin yalnız doğrulanmış K kodları/ölçekleri GPU'da kalıcı;
embedding'de istenen ID'lerin satırları, başlıkta ardışık **128 çıkış
satırı** açılır. Başlık her seferinde bütün 32.000 sınıfı hesaplar.
Projeksiyonlar önceki gibi talepte okunur. KV asla SSD'ye gitmez.

İki yeni süreçte GPU 0, aynı 16 token prefill + 3 ortak geçmiş decode.
Her iki modda da **4 × 32.000** skor eski tam-K canlı ve KV'siz referansa
karşı aynı argmax ve atol=rtol=0,002 içinde olmalı. 224 projeksiyonun
her adımda kaynak ve bayt faturası aynı olmalı. İki ortak matris ilk
kurulumda bir kez tam okunup sonrasında dosyadan yeniden istenmemeli.
Kıyas: canlı PyTorch tahsislerinin model kurulumu sonrası düzeyi ve tüm
istek boyunca zirvesi; ayrılmış bellek (reserved) ayrıca. Başarı için
her iki tahsis metriğinde de **en az 768 MiB** azalma aranır; tüm
istemci VRAM'i, gecikme ya da native kabul tavanı bu sayılardan çıkmaz.
Başka veri, performans istemi veya yeni model indirme yok.

Dört adımdaki bellek ve skor kapısı geçerse, ek regresyon: eski sabit
iki K-tail panelindeki (WikiText, Shakespeare) bütün 8.192 hedef kaybını
arşivdeki aynı tam-önek FP32 sözlük sonucuna karşı sınayacağız. Her bir
hedefte mutlak NLL farkı ≤0,0001 nat ve panel başına göreli PPL farkı
≤%0,001 olmalı. Bunlar açılmış panellerdir; yalnız uygulama eşliği,
yeni kör kalite veya hız sonucu değildir.

## Sonuç: dört gerçek adım ve iki panelde eşlik geçti

Tam K-önek kodlarını değiştirmeden **tepe canlı PyTorch CUDA tahsisinden
824,06 MiB** kazanıldı. Önceden belirtilen en az 768 MiB hem kurulum hem
tepe için geçildi. Birim MiB (2²⁰ B):

| GPU 0'da yeni süreç | Yoğun iki matris | Paketli iki matris | Fark |
|---|---:|---:|---:|
| İki sözlük modülünün kalıcı tensörleri | 1.000,00 | 172,85 | −827,15 |
| Model kurulduğunda canlı PyTorch CUDA tahsisi | 1.001,02 | 177,05 | −823,96 |
| Kurulum + dört adım boyunca en yüksek canlı tahsis | 1.338,48 | 514,42 | −824,06 |
| Allocator tarafından ayrılmış en yüksek alan (reserved) | 1.440,00 | 536,00 | −904,00 |

İlk iki tahsis ölçümü boş süreç başlangıcına göre; allocator reserve'i
ayrıca verilmiştir. Sürücü, CUDA bağlamı ve kütüphane çalışma alanlarının
tamamı bu sayaçta olmayabilir. Bunlar aynı çalışan programın iki fiziksel
GPU ölçümü, **toplam istemci VRAM tavanının kanıtı değil**.

- Her kolda dört seçim: **28713, 4397, 28723, 415**. Aynı geçmişteki
  4×32.000 logitte en büyük yoğun/paketli fark **0,00000763**, arşivdeki
  KV'siz tam yeniden çalıştırmaya göre paketli maksimum **0,00001240**.
  32 katmanın canlı KV'si cihazda, 4.194.304 → 4.980.736 B.
- Embedding 16+1+1+1=19 satır açtı (tek seferde en fazla 16). Başlık
  dört adımda toplam 128.000 çıktı satırı açtı (bir seferde 128); sözcük
  dağarcığı, doğruluk ve okuma kontrolleri için küçültülmedi. Her iki
  ortak matrisin başlangıç dosya faturası aynı: 181.268.480 B dosya,
  181.248.000 B sıkıştırılmış gövde. Sonraki çağrılarda ikisi için
  ek dosya erişimi gerekmedi. Her adımda 224 talep-yüklemeli projeksiyonun
  4.187.357.184 B dosya / 4.185.391.104 B gövde faturası değişmedi.
- Her açık panelde 64×64 farklı hedef. WikiText PPL **16,8854224 →
  16,8854235**, hedef başına en büyük mutlak NLL farkı **0,00004240**;
  Shakespeare **20,5287606 → 20,5287596**, en büyük fark **0,00004319**.
  Toplam 8.192 hedefin tamamı 0,0001 toleransında. İki panelin mutlak
  göreli PPL farkı da %0,000007'den az. Bu, sözlük uygulamasının
  regresyon kontrolü; yeni kuantizer veya yeni kör dil kalitesi iddiası değil.

### Neden önemli, neden henüz bir hız sonucu değil?

4 GiB senaryosundaki eski **512 MiB GPU + 2.304 MiB RAM** paket havuzlarını
tam K gövdesine uygularsak, mevcut çalışma kümesinin iyimser yeniden okuma
alt sınırı 1.232.601.088 B/adım. İki ağırlığın depolamasından çıkan
867.328.000 B'nin tamamını ek, yararlı kalıcı pakete çevirebilsek bile
alt sınır **365.273.088 B/adım** kalır. Bu sadece tasarım hesabı; yeni
kod bu alanı henüz projeksiyon önbelleğine vermedi. Belgelenmiş sıcak
Q4_K_M dosya okumalarının önüne geçildiği veya 2 GiB/4 GiB zarflarına
sığıldığı çıkarılamaz. Ayrıca 128 satırlık başlık daha fazla küçük GPU
işi başlatabilir. Sonraki deney: aynı doğrulanmış kodlarla boşalan alanı
talepte dolan GPU paket önbelleğine ver; aynı isteklerde yüksek/sınırlı
kapasiteyi gerçek dosya, H2D, duvar saati ve aynı logitlerle karşılaştır.
Yeni model ailesine geçiş için [ayrı sistem kapısı](CROSS_FAMILY_DECISION.md)
geçerli.

### Denetim ve tekrar

WSL2 Ubuntu, ext4, fiziksel RTX 4090 GPU 0, sürücü 610.88, Torch
2.7.1+cu126, TF32 kapalı, FP32 projeksiyon, batch 1, girdi 16 ve üç
artımlı adım. Ayrı süreçler, ön ısıtma yok; benchmark gecikmesi yok.
Panel tekrarında batch 64, bağlam 64, KV kapalı. Ortamlar arası taşınan
kayıtlar ağırlık değil. Tam K önceki geliştirme kontrolü (GGUF kaynaklı);
üretim davranışının varsayılanı değişmedi. WSL: `$r/krank.kP7yli`,
Mac: `build/krank-kP7yli`. Bellek, skor ve panel kabulleri WSL/Mac'te
bayt bayt aynı: SHA-256
`b2c34b756f0c0ff8ba07044f6d18329a9998db60883c60d3426bca129fe723e7`
ve `eddf1721f83248ad38c16e658dabdcf07c09f1cb8287bcc5df2f6b6426cfb294`.
WSL'de fiziksel CUDA testi dahil 706/706 geçti; Mac'te 701 geçti,
5 açık platform atlaması; native 13 geçti, 20 platform atlaması.

```sh
export PYTHONPATH=src
python scripts/audit_k_aux_memory.py build/krank-kP7yli \
  build/kanchor-Zb7skB/out/decode build/kanchor-Zb7skB/packs/manifest.json
python scripts/audit_k_aux_panels.py build/krank-kP7yli build/ktail-q0eNje
```

GPU'da tekrar için iki **yeni** çıktıda ayrı ayrı
`run_k_aux_memory.py {dense,packed} ROOT PACKS CERT CAL CRC_SO OUT HIDDEN1 HIDDEN2 HIDDEN3`;
GPU-0 maskesi, CUDA kilidi, offline ortam ve kanıt worker'ının kaynakları
görmediği tmpfs görünümü zorunlu. K-tail panel tekrarı yalnız sabit
`holdout --arm full --packed-vocabulary` ile yapılır.
