# Mistral-7B: uzun prompt ve geleneksel katman offload kontrolü

## Önceden belirlenen protokol

Mevcut Mistral-7B-v0.1 ağırlıkları, tek istek, greedy, hazır token ID'leri:
önceden dondurulan sinyal deneyinin **fit satırı 0**. İlk 16, 32, 64 ve 128 ID iç
içe öneklerdir; tokenizer süresi ölçülmez. Kalite için yeni bir test seti değil.
HARP-Q W4 (iki residual aşama), GPU/RAM **paket saklama** sınırı ayrı ayrı 256 MiB,
sabit ortak tensörler ve aktif KV GPU'da. Tam 32 blok, 224 projeksiyon.

- Her HARP-Q kolu ayrı süreçte, paket önbelleği boş ve ısınma yok.
  İlk gruplu doğruluk koşusu derleme/dönüşümle çakışabilir: hız karşılaştırmasına
  katılmaz. Ardından bir izole eski seri koşu ve bir izole sekiz-satırlı koşu.
  Her kol 128 gerçek girdi tokenını bir kere işler; dört uzunluk **aynı koşunun
  ilişkili ara ölçümleri**, dört bağımsız tekrar değildir. Kısa öneklerde ilk
  greedy ID gözlenir ama sıradaki gerçek girdi ID'sinin yerine geçirilmez.
  128'den sonra dört greedy ID üretilir (üç ek ileri adım).
- Monotonik saat: çocuk süreç başlatımı → doğrulanmış model ve CUDA oturumu hazır
  → ilgili öneğin ilk greedy ID'si host'ta hazır. Bu uygulama girişinde metin,
  kuyruk, ağ veya ekran gecikmesi yok. Setup girdinin doğrulanmasını da içerir.
  Prefill, tokenların geri kalanını veya logitlerin diske yazılmasını içermez.
  Her grup sonunda senkronizasyon var. Decode adımları ayrı; medyan/tail servis
  iddiası yok. OS sayfa cache'i temizlenmez, HARP-Q projeksiyonları direct I/O.
- İki HARP-Q yolunun 128×32.000 prompt logiti, ayrı çalışan sabit yoğun
  **aynı W4** referansına rtol=atol=0,002; tüm konumların argmax'ını ayrıca
  denetle. Üç ilave decode konumunu iki native yol arasında karşılaştır.
  Her packet geçişinde eski dört-token doğrulanmış cold/warm sayaçlarını
  yeniden iste. Dört ara ölçümden servis yüzdelikleri çıkarma.
- Harici kontrol: aynı özgün safetensors'tan yerelde üretilen GGUF Q4_K_M,
  [llama.cpp b6000](https://github.com/ggml-org/llama.cpp/tree/4762ad7316dcdec20016ab5985fb46a27902204d).
  Aynı ID'ler, dört greedy çıktı, eşzamanlı başka deney yok; her önek için
  yeni süreç ve kendi uzunluğunda tek native prompt batch'i. İki katmanı
  GPU'ya alan CPU-mmap/GPU hiprit ve 33/33 GPU katmanı. Çıktı günlüğünden
  gerçek model buffer boyutlarını doğrula. mmap sıcaklığı eşitlenmediğinden
  bu, mühendislik bağlamıdır: **aynı RAM limiti, aynı kuantizer, BF16 kalite
  paritesi veya fiziksel SSD okuma karşılaştırması değildir**.

Kalite kontrolü zamanlamadan ayrıdır: [daha önce sabitlenen sekiz WikiText-2
validation penceresi](MISTRAL_HELDOUT_QUALITY.md), 1.024 hedef. Aynı 128 input
ID'sini pencere başına yeni KV ile ver, tüm 32.000 logiti çıkar, kaydırılmış
etiketlerle NumPy FP64 NLL ve PPL hesapla. GGUF kontrolü 33 GPU katmanı,
eski HARP-Q ve özgün ağırlık değerleri değişmez. Bu **tam WikiText skoru değildir**.

## Sonuç: paket paylaşımı işe yarıyor, motor henüz rekabetçi değil

Ubuntu 24.04.4, kernel 6.11.0-28, Ryzen 9 7950X, RTX 4090 24 GB, PCIe 4×16,
sürücü 580.178.04, CUDA 12.0.140, GCC 12.4, Torch 2.7.1+cu126, Samsung 980
PRO/ext4. HARP-Q eager FP32, TF32 kapalı; llama.cpp kendi quantize CPU/CUDA
kernelleri, 8 CPU thread, mmap açık, 256 konumluk bağlam, warm-up yok.
Model açıldıktan sonra host'ta ilk greedy ID hazır olana kadarki **prefill**
süresi ile çocuk süreç başlangıcından itibaren **toplam süre** aşağıda ayrı.
Baytlar hizalı direct read istekleri; donanımın NAND sayaçları değil.

| Prompt tokenı | Seri prefill (s) | Gruplu prefill (s) | Seri / gruplu toplam (s) | Seri / gruplu SSD (GB, ondalık) |
|---:|---:|---:|---:|---:|
| 16 | 60,50 | 9,98 | 89,84 / 39,73 | 53,18 / 7,09 |
| 32 | 127,27 | 19,59 | 156,62 / 49,33 | 105,86 / 13,67 |
| 64 | 260,89 | 38,77 | 290,23 / 68,52 | 211,23 / 26,84 |
| 128 | 528,51 | 77,09 | 557,86 / 106,83 | 421,95 / 53,18 |

128 tokenda açılış hariç **6,86×**, açılış dahil **5,22×**: yalnız kendi
eski seri yoluna karşı. Kurulumun kendisi seri/gruplu **29,35/29,75 s**.
Aynı girdide H2D 440,69 → 55,32 GB. Sonraki üç tek-token adımında ise
SSD değişmedi: **3.292.528.640 B/token**. Gruplu koşunun decode süreleri
4,322 / 4,327 / 4,327 s; seri 4,200 / 4,181 / 4,170 s. Decode hızlanmadı.
Her iki kolda da PyTorch allocated tepe 1.138.572.800 B; bu **tüm süreç
VRAM'i değil**. Buna ek olan native GPU cache 256 MiB, transfer slotu
256 KiB, aktivasyon çalışma alanı seri 115.204 B / gruplu 921.604 B.
Her iki yolda aynı dört üretilen ID: `[842, 28705, 13, 13]`.

Bağımsız yoğun W4'e karşı her koşunun **4.096.000** prompt logitinde en
büyük mutlak hata seri/gruplu 0,00008202 / 0,00008512; her ikisi 128/128
argmax. Üç ek üretim konumunu da içeren native seri–gruplu karşılaştırması
4.192.000 logit, 131/131 argmax, en büyük hata 0,00001812. İki gruplu
koşunun logit değerleri birebir aynı. Cold/warm paket sayaçları her
traversal'da doğrulandı; bir ortalamadaki azalmadan çıkarım yapılmadı.

**Geleneksel kontrol, aynı özgün checkpoint ve aynı girdi ID'leri:** 128
tokenlık önek, her satır ayrı yeni süreç. Yalnız `model buffer` alanları
gösterilir; mmap boyutu fiziksel RAM/RSS değildir. OS sayfa cache'i sıcak
olabilir (aynı dosya birkaç kez açılır). llama.cpp'de son prompt logiti
istenir; HARP-Q kalite denetimi için her konumun logitini GPU'da tutar.

| Çalıştırıcı | GPU model buffer | CPU mmap model buffer | Açılış (s) | Prefill (s) | İlk token toplam (s) | Sonraki 3 token (ms/adım) |
|---|---:|---:|---:|---:|---:|---|
| llama.cpp Q4_K_M, 2/33 GPU katmanı | 265,00 MiB | 3.900,37 MiB | 0,421 | 0,265 | 0,686 | 71,2 / 67,2 / 67,2 |
| llama.cpp Q4_K_M, 33/33 GPU katmanı | 4.095,05 MiB | 70,31 MiB | 0,671 | 0,074 | 0,745 | 13,1 / 6,2 / 6,5 |

Tam GPU'da açılış daha pahalı, hazır modelin prefill/decode'u daha hızlı.
Hibrit kontroldeki 265 MiB **model GPU buffer'ı** HARP-Q'nun 256 MiB
**paket cache'i** ile aynı toplam kaynak değildir (örneğin HARP-Q ortak
tensörleri de GPU'da). Bu makinede model normalde varken SSD yolunu zorlamak
kazandırmadı. Ne eşit-bellek Pareto üstünlüğü ne başka bir GPU'ya genelleme var.

Bir sonraki deney için nicel sınır: aynı 3,293 GB'ı **67 ms** içinde
okumayı gerektiren bir tasarım yalnız ağırlık için yaklaşık **49 GB/s**
ister. Bu bir ölçüm değil, bayt/süre hesabıdır. Önceki [aynı SSD'nin
doğrudan sıralı okuma mikrotesti](HOST_BASELINE.md) 5,59 GB/s idi.
Bu nedenle yalnız CUDA hesabını hızlandırmak hedefe yetmez: kıyaslanabilir
RAM/VRAM altında token başına gereken SSD baytını azaltmak gerekir.

**Doğrulama kalitesi:** Q4_K_M PPL **10,9499** (NLL 2,39333; doğru
top-1 537/1.024, özgün top-1 ile 974/1.024). Aynı etiketlerde önceki
özgün ağırlık/FP32 **10,8590**, HARP-Q W4 **780,9948**, W6 **12,4062**.
Tüm sıralı kelime skorları saklandı; çıktı kimliklerinin tek bir prompt'ta
denk gelmesi bu farkı yakalamıyor. GGUF dosyası 4.368.439.488 B,
SHA-256 `5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32`.
Kuantizerler ve aritmetikler farklı; bu pratik bir karşılaştırma, hatanın
tek bir nedenini izole eden deney değil.

**Canlı kullanıcı çıktısı (ayrı koşular).** İlk ID stdout borusundan
okunduğu anda ölçüldü; sonraki istekte saat önceki isteğin `done` olayından
başlar. Mistral `The sky is` iki kez: 34,44 / 4,40 s; aynı dört ID
`[272,3607,354,272]`. İlk ve ikinci prompt SSD trafiği 3,796 / 3,293 GB.
TinyLlama kısa–uzun–kısa: 7,34 / 1,90 / 0,90 s; ilk ve son kısa metin
`[278,4046,29889,13]`, uzun metin `[450,937,1158,471]`. Son kısa
prompt'un SSD trafiği 537.788.416 yerine 344.981.504 B. Beş isteğin
tamamı eski bağımsız çıktı ve beklenen trafikle eşleşti. Beş istekten
servis gecikmesi dağılımı çıkarılamaz.

## Tekrar

CUDA açık sm_89 HARP-Q derlemesi ve dört-token referansları için
[önceki kurulum](PACKET_PREFILL.md). Aşağıdaki değişkenler Ubuntu'daki
doğrulanmış paketlerdir. `OUT` yeni ve boş bir dizin olmalı. Aynı GPU'da
derleme/dönüşüm bitmeden performans kollarını başlatma.

```sh
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
MODEL=/home/ilkergalipatak/harpq-mistral.1EkKjY
TINY=/home/ilkergalipatak/harpq-st.gKCN4t
SIGNAL=/home/ilkergalipatak/harpq-signal.UUfSZJ
QUALITY=/home/ilkergalipatak/harpq-mistral-quality.15MQVA
PREV=/home/ilkergalipatak/harpq-prefill.rJEfnc
LIB=$PREV/src/build/cuda/native/cuda/libharpq_torch_projection.so
OLD=/home/ilkergalipatak/harpq-mixed.IZ5ueW/src/build/cuda/native/cuda/libharpq_torch_projection.so
OUT=$(mktemp -d)
for mode in functional8 serial group; do
  w=8; lib=$LIB; if [ "$mode" = serial ]; then w=1; lib=$OLD; fi
  "$PY" scripts/scale_mistral_prompt.py --width "$w" --assets "$MODEL" --library "$lib" \
    --signal "$SIGNAL" --output "$OUT/$mode" || exit 1
done
"$PY" scripts/audit_prompt_scaling.py --root "$OUT" --signal "$SIGNAL" --old-library "$OLD" \
  --library "$LIB" --output "$OUT/native-audit.json"
"$PY" scripts/check_packed_requests.py --tiny "$TINY" --mistral "$MODEL" --library "$LIB" \
  --previous "$PREV" --output "$OUT/streams" --result "$OUT/streams.json"
```

GGUF **yerelde**, aynı iki doğrulanmış kaynak shard'dan oluşturulur. Derleme
aracı veya GGUF HARP-Q çalışma zamanı bağımlılığı değildir. Mevcut Torch
ortamını değiştirmeden yalnız dönüştürücünün Python modülleri ayrı dizine
eklenir. Resmi [model dönüştürücü](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/convert_hf_to_gguf.py)
ve [C API](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/include/llama.h).

```sh
git clone --depth 1 --branch b6000 https://github.com/ggml-org/llama.cpp.git "$OUT/llama"
test "$(git -C "$OUT/llama" rev-parse HEAD)" = 4762ad7316dcdec20016ab5985fb46a27902204d || exit 1
cmake -S "$OUT/llama" -B "$OUT/llama-build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT/llama-build" -j 5 --target llama-quantize llama-bench
"$PY" -m pip install --no-deps --only-binary=:all: --target "$OUT/converter-deps" sentencepiece==0.2.0 protobuf==5.29.5
PYTHONPATH="$OUT/converter-deps" "$PY" "$OUT/llama/convert_hf_to_gguf.py" "$MODEL/assets" \
  --outtype f16 --outfile "$OUT/mistral-f16.gguf"
"$OUT/llama-build/bin/llama-quantize" "$OUT/mistral-f16.gguf" "$OUT/mistral-q4_k_m.gguf" Q4_K_M 8
g++-12 -O3 -std=c++17 scripts/llama_prefix_control.cpp -I "$OUT/llama/include" -I "$OUT/llama/ggml/include" \
  -L "$OUT/llama-build/bin" -Wl,-rpath,"$OUT/llama-build/bin" -lllama -lggml -o "$OUT/prefix-control"
"$PY" scripts/run_llama_prefix_control.py --signal "$SIGNAL" --exe "$OUT/prefix-control" \
  --gguf "$OUT/mistral-q4_k_m.gguf" --output "$OUT/external"
"$PY" scripts/score_llama_control.py --quality "$QUALITY" --exe "$OUT/prefix-control" \
  --gguf "$OUT/mistral-q4_k_m.gguf" --output "$OUT/quality" --result "$OUT/quality.json"
```
