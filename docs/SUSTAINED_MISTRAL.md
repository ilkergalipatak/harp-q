# Mistral-7B: 32 tokenlık gerçek greedy üretim

Soru: [dört çıktı ve üç sıcak adımda](STAGE_SOURCE_REUSE.md) görülen
trafik, önbellek doluluğu ve KV davranışı daha uzun bir istekte de sürüyor
mu? Çıktı sonraki adıma **modelin kendi argmax'ı** olarak girer. Hazır bir
devam metnini sisteme okutmak üretim sayılmaz. Donmuş WikiText
protokolünün ikinci satırındaki ilk 16 ID kullanılır; EOS=2 gelirse dur,
yoksa 32 yeni tokenda kes. Bu tek istek, servis yük testi değildir.

Mistral-7B-v0.1, batch=1, Ubuntu 24.04.4 / RTX 4090, sürücü 580.178.04,
CUDA toolkit 12.0.140, PyTorch 2.7.1+cu126, Samsung 980 PRO/ext4.
[Sınırlandırılmış deneydeki](CONSTRAINED_W6.md) özel model kopyaları kullanılır:
her süreçte model dosyaları soğuk (`mincore`), swap yok; 2 veya 4 GiB host
cgroup tavanı, 2.560 MiB CUDA MPS istemci tavanı (16/2561/16 MiB gerçek
tahsis tanığı). Isınma yok. HARP-Q W6: 8+8 prompt, 256 MiB GPU temel paket
cache'i; host tavanına göre 256/1.280 MiB kompakt RAM cache'i, aşama
boyunca doğrudan kaynak yeniden kullanılır. llama.cpp Q6_K: aynı özgün
checkpoint'ten, 10/33 GPU katmanı, CPU mmap, 8 iş parçacığı. İki yönteme
aynı girdi ve sınırlar verilir; metinleri aynı olmak zorunda değildir.

### Sonuç: ağırlık saklama alanı sabit; sıcak okuma token başına tekrarlanıyor

Dört kol da EOS'a gelmeden 32 token üretti. Aşağıdaki 31 aralık aynı
isteğin ardışık adımlarıdır. Geçen süre açılıştan 32. tokenın bildirimine
kadar; toplam okuma yalnız 31 decode adımı için, ondalık GB.

| Motor / host tavanı | İlk token (s) | 32. token (s) | Decode medyanı (s) | İstek içi p95 (s) | Decode okuması toplam (GB) |
|---|---:|---:|---:|---:|---:|
| HARP-Q W6 / 2 GiB | 45,535 | 217,854 | 5,558 | 5,568 | 159,740 |
| Q6_K / 2 GiB | 4,859 | 42,558 | 1,204 | 1,367 | 125,410 |
| HARP-Q W6 / 4 GiB | 44,770 | 199,640 | 4,995 | 5,001 | 125,488 |
| Q6_K / 4 GiB | 4,319 | 14,198 | 0,293 | 0,500 | 12,251 |

HARP-Q'da her sıcak adımda süreç okuması 2 GiB'de tam **5.152.890.880 B**,
4 GiB'de **4.048.015.360 B**; her ikisinde ağırlık H2D **5.294.946.304 B**.
Ek RAM disk okumalarını azaltıyor, GPU aktarımını değil. Q6_K 4 GiB'de de
her adımda okudu; süreç okuması 117.112.832–1.724.461.056 B arasında
değişti. Bu istekte hem iki hem dört GiB sınırında konvansiyonel yol daha
hızlı. Sonucu yalnız quantizer'a bağlamıyoruz: hesap yerleşimi, dosya
formatı, kernel ve önbellek politikası da farklı.

İlk çıktıdaki aktivasyon geçmişi 16 konum (4 MiB), son çıktıda 47 konum
(11,75 MiB). 32. çıktı henüz bir sonraki geçişe girmediği için
16+32 değil, 16+31 konum bulunur. Her adımda 32 katmanın K/V değerleri
GPU'da kalır; bu artış ağırlıkların tamamının GPU belleğine alınması değildir.

GPU temel paket önbelleği için 268.435.456 bayt ayrıldı; bunun 267.407.360
baytı gerçek paket içeriği. Her temel paketin decode başına yalnız bir kez
kullanıldığı aynı politikada, kusursuz yerleşim kalan 1.028.096 baytın
tamamını yararlı hale getirse bile ağırlık H2D trafiğinde tasarruf
%0,02'den az olur. Bu bir **üst sınır**, ölçülmüş bir hızlanma değil.

Ayrı bir **çevrimdışı** soru: daha önce görülen 2–4 tokenlık son ekleri
bulup tarihçeden en fazla üç token önermek aynı istek için ek doğrulama
satırları sağlayabilir miydi? Önerici her adımda yalnız o zamana kadarki
geçmişi görür. Bu dizide **sıfır öneri** çıktı: tahmini geçiş sayısı
31 → 31. Spekülatif bir GPU yolu çalıştırılmadı, hızlanma gösterilmedi.

### Doğrulama ve yorum sınırları

- Her HARP-Q ileri geçişinde modelin 224 projeksiyonu doğru sırada olmalı.
  GPU'daki 32 K + 32 V tensörünün cihazı, şekli, FP32 türü ve baytları
  denetlenir. GPU/RAM paket doluluğu, kaynak açma sayısı, isabetler, SSD ve
  H2D sayaçları manifestten ayrıca tekrar hesaplanır.
- Ölçümler bittikten sonra **ayrı, bellek tavanı uygulanmayan** süreç
  üretilen gerçek diziyi tek nedensel dense W6 geçişinde skorlar. Bu
  referans yalnız bir yoğun projeksiyon matrisini GPU'da tutar. Ham dizinin
  son çıktı tokenı modele geri verilmez. Her konumda 32.000 logit kontrol
  edilir (`atol=rtol=0.002`); 32 greedy karar tam eşleşmelidir. Ayrıca iki
  HARP-Q bütçesinde bütün logit dosyaları bit düzeyinde eşleşmelidir.
- Gözlenen sonuç: 47 konum × 32.000 = **1.504.000 logit** tolerans
  içinde; en büyük mutlak fark **0,0001316071**. Konum bazında 47/47
  argmax ve üretilen 32/32 token bağımsız W6 referansıyla eşleşti. İki
  HARP-Q koşusunun ham logit dosyaları birebir aynıydı. Referans,
  kuantize ağırlığın doğru yürütüldüğünü sınar; özgün modelin çıktısıyla
  aynı olduğunu göstermez.
- İlk token süreleri süreç açılışını içerir. Sonraki süreler süreçteki
  ardışık token bildirimleri arasındaki aralıktır. İstek içi p95, en az 20 adım varsa
  sıralı sürelerde en yakın üst sırayı kullanır; bağımsız istekler üzerinden
  ölçülmüş bir servis p95'i değildir. H2D ile Linux blok okuması ayrı
  ölçülerdir. HARP-Q kalite denetimi için tüm çıktı logitlerini GPU'da
  tutar; bu araç maliyeti bellek ölçümüne dahildir. Tek serbest devamdan
  dil kalitesi veya PPL sonucu çıkmaz.

### Yeniden çalıştırma

Test edilen kaynak: `2332eb6`. Ubuntu'da bu commit'in temiz kopyasından
tekrar üretilen denetim JSON'u ilk raporla aynı; SHA-256:
`22270748692415c6e811c6735bcc03f2be3816b3e12812e0b145d25e8e30d6e6`.
Mac ve Ubuntu referans paketinde 318'er Python testi, smoke ve iki golden
doğrulaması geçti. Mac'te 10 native test geçti; platforma özgü 18 test
açık nedenle atlandı. Yeni C++ karşılaştırma aracı Ubuntu'da derlenip iki
bütçede çalıştırıldı; değişmeyen tam CUDA CTest paketi bu deneyde tekrarlanmadı.

Ubuntu'da kaynak ve küçük denetim çıktıları `harpq-sustained.5kbMvU`;
model ve kısıtlandırılmış koşular `harpq-budget.Vff0L5` içinde. Aşağıdaki
denetim mevcut verilere salt okunur erişir ve yalnızca yeni rapor yazar:

```sh
E=/home/ilkergalipatak/harpq-sustained.5kbMvU
B=/home/ilkergalipatak/harpq-budget.Vff0L5
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB=/home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda/native/cuda/libharpq_torch_projection.so
cd "$E/verified"
PYTHONPATH=src "$PY" scripts/audit_sustained.py --root "$B" --ids "$Q/protocol/ids.npy" \
  --library "$LIB" --control "$E/src/build/sustained-control" --oracle "$E/oracle" --output "$E/replay-new.json"
```

Yeni zamanlama için ayrı özel bütçe dizini oluştur; önceki deneyi veya
kullanıcı model dosyalarını değiştirme. [Temel cgroup ve derleme tarifi](CONSTRAINED_W6.md#tekrar-ve-iz-sürme)
geçerli. Bu checkout'taki `llama_prefix_control.cpp` dosyasını
`-DHARPQ_SCOPE` ile `build/sustained-control` olarak derle. Dört yeni
systemd servisi sırayla `budget_scope.py --sustained` çalıştırır:
`sustainedH4` (4/1280), `sustainedQ4` (4), `sustainedQ2` (2) ve
`sustainedH2` (2/256); HARP-Q için `--compact-ram --sources stage`,
servis başına 480 s üst sınır. Sonra `scripts/replay_sustained.py` ile
H4 koşusunun ürettiği ID'ler üzerinde bağımsız yoğun referansı oluştur.
