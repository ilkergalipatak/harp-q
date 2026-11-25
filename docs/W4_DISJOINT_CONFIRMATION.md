# Sabit Mistral W4 paketleri: ayrık test doğrulaması

## Skorlardan önce sabitlenen sözleşme

Tek aday [kalibrasyonda kullanılan](W4_GROUP_BALANCE.md) 224 iki-aşamalı
projeksiyondur. Receipt SHA-256
`418cf1bb4883e619529365b059761ca6feca989ba175cdf4de7a0de7d7d5c639`.
Paket üretimi, yeni ölçek/kalibrasyon, ayar araması yok. Önceki kalibrasyon
raporu `0464412ae71c2a9e5d8fa7ba1b1758e7e760879ffa3418d1baf7a1ab6941070f`.

1. Sabit WikiText-2 raw **test** dosyasının Mistral tokenizer'ıyla elde
   edilen 334.660 ID'sini 128 eşit dilime ayır. Her dilimin içinde 65 ID al:
   başlangıcı dilim ortası eksi 32'ye en yakın uygun tamsayı (eşitlikte
   küçük olan). Önceki mixed/interactions/signal deneylerinin 96×129-ID
   ve K/V-swap deneyinin 32×65-ID test aralıkları ile arada en az 64 ID
   kalmalı. Yeni pencereler birbirinin aynı olamaz; hiçbirinin tam 65-ID
   dizisi özgün WikiText train token akışında bulunamaz. Bu denetim
   başarısızsa yeni bir pencere seçilmez. Bu, modelin ön eğitim verisi
   hakkında bir garanti değildir. Test adreslerini ve ID hash'lerini ilk
   GPU koşusundan önce sabitle. Veri veya model indirme.
2. 128 pencere × 64 ardışık sonraki-token hedefi. Pencereler arası KV yok.
   Dört 32-pencerelik panel, panel j için sıralı pencereler j,j+4,… .
   Eski W4, değişmemiş aday W4, özgün BF16 değerleriyle FP32, llama.cpp
   Q4_K_M aynı ID ve etiketleri görür. GGUF bir kalite kontrolüdür,
   eşit fiziksel boyut veya hız kontrolü değildir. Dört kolun bütün
   logitlerinden kaybı ayrıca FP64 log-sum-exp ile yeniden hesapla.
3. Birincil: aynı baytlı aday eksi eski W4. Ortalama fark ≤−0,05 nat/hedef,
   en az 96/128 pencerede kesin iyileşme ve %95 bootstrap üst sınırı <0
   birlikte gerekli. Belirsizlik için metindeki sırayı geri kur; ardışık
   dörder pencereyi bir blok say, 32 bloğu 10.000 kez yerine koyarak
   örnekle (PCG64, seed 20261125). Bu dört-pencerelik komşuluklar makale
   kimliği değildir. Sonucu gördükten sonra başarısız pencereleri çıkarma,
   aday veya eşik değiştirme. İkincil PPL = exp(tüm hedeflerde ortalama NLL).
4. Her panelin ilk penceresinde gerçek sınırlı paket yoluyla **4+1**
   pozisyon: dört girdiyi birlikte işle, gerçek beşinci girdiyi aynı
   GPU KV'yle tek adım ilerlet. Serbest üretim değil, teacher forcing.
   Her adımda 224 projeksiyon, eksiksiz W4, 23.552 paket, sıfır ağırlık
   cache'i ve önceki adayla aynı hizalı/H2D baytları. Beş konumun tüm
   32.000 skorunda yoğun adayla atol=rtol=0,002 ve aynı argmax.
   KV'nin ilk dört konumu değişmemeli. Bu bir gecikme deneyi değildir.

## RTX 4090 sonucu: aynı baytta iyileşme doğrulandı, Q4_K_M önde

Ubuntu 24.04.4, RTX 4090, NVIDIA 580.178.04, Torch 2.7.1+cu126,
ext4. WikiText-2 raw test, 128 ayrı 65-ID penceresi, pencere başına
64 nedensel tahmin. Tablo, dört panelde saklanan bütün 32.000-sözcüklü
logit satırlarından FP64 ile yeniden hesaplandı. NLL ve PPL'de düşük iyi.

| Aynı 8.192 hedefte temsil | Ortalama NLL (nat/hedef) | PPL |
|---|---:|---:|
| HARP-Q, önceki W4 | 5,77450 | 321,98 |
| HARP-Q, sabit yeni W4 | 3,27473 | 26,44 |
| llama.cpp Q4_K_M | 2,95161 | 19,14 |
| Özgün BF16 ağırlıklar, FP32 hesap | 2,93101 | 18,75 |

Yeni eksi önceki W4: **−2,49978 nat/hedef**, %95 metin-sıralı blok
bootstrap aralığı **[−3,04061; −1,98360]**. 128 pencerenin **116**’sında
kayıp kesin olarak daha düşük. Önceden konulan üç eşik birlikte geçti.
İki HARP-Q temsili aynı hizalı W4 projeksiyon baytlarına sahip; buna rağmen
yeni W4, konvansiyonel Q4_K_M'den hâlâ **+0,32312 nat/hedef** geride.
Bu bir tek-model, tek-derlem doğrulamasıdır; rakibe üstünlük, tüm dağılımlarda
genelleme veya aynı gecikme/bellek bütçesinde kazanım sonucu değildir.

Kalite tablosu **tam** test girdilerinde yoğun matematik referanslarından
gelir; tüm 8.192 konumun native SSD yolunda yürütüldüğü iddia edilmez.
Ayrı native örnek: dört panelin her birinde iki gerçek ileri geçiş, toplam
20 pozisyon ve 640.000 skor. En büyük mutlak fark **0,00004673**, 20
argmax'ın hepsi aynı. Her geçişte 224 projeksiyon, 23.552 paket, sıfır
ağırlık-cache isabeti, 3.795.845.120 B doğrudan ağırlık okuması ve
3.708.235.776 B H2D; aktif KV GPU'da. Bu tutarlar **geçiş başına**,
her token başına değil. Eşzamanlı kalite işleri ve zamanlama warm-up'ı
olmadığı için buradan hız veya peak bellek sonucu çıkarılmaz.
Bağımsız denetim SHA-256:
`a74267ba97f9a976f7865b9005f4a78d938a736012cac03e849b0e1b23afa0f4`.

## Ubuntu'da çevrimdışı tekrar

Protokol `48874c8`, giriş seçimi ve koşucu `33a351f`, bağımsız puan
denetimi `14ee123`. Kullanılan Mistral-7B-v0.1 revizyonu
`27d67f1b5f57dc0953326b2601d68371d40ea8da`. Panel adı veya sırasına
güvenilmez: doğrulanan parquet, tokenizer, eski test aralıkları, model
ve ağırlık makbuzları ile dört panelin NPY hash'leri protokole bağlıdır.
Ham dosyalardan iki ayrı hazırlama aynı protokol SHA-256'sını verdi:
`fad2c305a752eba2a0c02cc4bd6b41cc3ad67490d308228a626c256de323daf3`.

```bash
E=/home/ilkergalipatak/harpq-w4-confirm.xLPxfe
cd "$E/verified"
P=/home/ilkergalipatak/harpq-mistral.1EkKjY
CAL=/home/ilkergalipatak/harpq-w4-dc.UYVR9o
PRIOR=/home/ilkergalipatak/harpq-kvshift.5AnKxY/inputs
TRAIN=/home/ilkergalipatak/harpq-calibration.kDmHUl/collection/data/wikitext-2-raw-v1/train-00000-of-00001.parquet
A=/home/ilkergalipatak/harpq-model-pilot.XXprIs
TEST="$A/assets/data/wikitext-2-raw-v1/test-00000-of-00001.parquet"
L=/home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda/native/cuda/libharpq_torch_projection.so
G=/home/ilkergalipatak/harpq-budget.Vff0L5/fixtures/q4.gguf
X=/home/ilkergalipatak/harpq-frontier.JjUrQ1/score-control
export PYTHON="$A/venv/bin/python"
# Son parametre yeni bir dizin olmalı; önceki paketlere yazılmaz.
bash scripts/w4_confirmation_pilot.sh "$P" "$CAL" "$PRIOR" "$TRAIN" "$TEST" "$L" "$G" "$X" "$E/holdout-repeat"
# Sadece kayıtlı ölçümleri yeniden denetlemek için:
PYTHONPATH=src:scripts "$PYTHON" scripts/audit_w4_confirmation.py \
  --root "$E" --cal "$CAL" --library "$L" --out "$E/replay-new.json"
```
