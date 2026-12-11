# HARP-Q

**Hierarchy-Aware Residual Progressive Quantization (`2+2+2+2`-bit) & Zero-Host-RAM-Mirror NVMe-to-GPU LLM Inference Engine**

HARP-Q runs frontier dense and Mixture-of-Experts (MoE) LLMs from **`1.24B` up to `744B` (`1,488 GB` BF16)** on consumer hardware (**`1.75–15.49 GB` GPU VRAM + `0.17–0.55 GB` Host RAM** — *no 400 GB CPU-RAM weight mirror!*). Weights are organized into 4096-byte aligned, hardware SSE4.2 CRC32C-verified progressive `2+2+2+2`-bit residual packets streamed directly across **NVMe → Pinned Ring → GPU**, with progressive precision downscaling (`p1` 2-bit base, `p2` 4-bit, `p3` 6-bit, `p4` 8-bit) and zero Python runtime dependencies (`harpq` CLI + OpenAI-compatible HTTP/SSE server).

### Key Links
- **Small-PC Quickstart (`S7`, CLI + OpenAI Server):** [`docs/QUICKSTART_SMALL_PC.md`](docs/QUICKSTART_SMALL_PC.md)
- **Technical Paper (`arXiv` LaTeX source & reproducible figure/table builder):** [`paper/harpq_arxiv.tex`](paper/harpq_arxiv.tex) · [`scripts/build_paper_assets.py`](scripts/build_paper_assets.py)
- **744B Frontier Milestones (`GLM-5.3`):** [`G74` (`<16 GB` Single-GPU 744B)](docs/G74_GLM53_744B_SMALL_PC_MOE_RESULT.md) · [`G75` (2.80× Batched Prefill, Native `blk.78` MTP & 4× RTX 4090 Full Layer-Pipeline)](docs/G75_GLM53_744B_MTP_PIPE_RESULT.md)
- **70B–120B & `sm_89` Prefill Milestones:** [`G72` (Lossless Open-Ended Speculative 70.6B)](docs/G72_DEEPSEEK70B_OPEN_SPECULATIVE_RESULT.md) · [`G73` (`gpt-oss:120b` in 4.15 GB VRAM)](docs/G73_GPTOSS120B_SMALL_PC_MOE_RESULT.md) · [`G76` (`sm_89` Pipelined MMA + FlashAttention-2 Prefill: `9,788–11,567 tok/s`, `78.5–92.8%` of `llama.cpp`)](docs/G76_SM89_PIPELINED_MMA_PREFILL_RESULT.md)
- **Live Engineering Log & ADRs:** [`docs/PROJE_GUNLUGU.md`](docs/PROJE_GUNLUGU.md) · [`docs/DECISIONS.md`](docs/DECISIONS.md) · [`docs/RTX_PROTOTYPE_MILESTONE.md`](docs/RTX_PROTOTYPE_MILESTONE.md)

### Sealed RTX 4090 (`sm_89`) Multi-Architecture Portfolio (`G61–G75`)

All entries below were measured on exclusively idle NVIDIA RTX 4090 GPU(s) (`0 MiB / 0%` verified via `nvidia-smi`), SHA-256 reconciled under `docs/evidence/`, with Linux `VmHWM` Host Peak RSS reported separately alongside GPU VRAM:

| Model (Architecture) | Format | Params | BF16 Size | Min VRAM | Host RSS | Peak Speed | Sealed Gate |
|---|---|---:|---:|---:|---:|---:|---|
| Llama-3.2-1B-Instruct (Dense) | `HQDN0001` | 1.24B | 2.5 GB | 2.22 GB | 0.165 GB | 464.9 tok/s | `G72` |
| Qwen3-1.7B (Dense, QK-Norm) | `HQSP0002` | 1.72B | 3.4 GB | 1.83 GB | 0.22 GB | 236.3 tok/s | `G63`, `G65-C` |
| Qwen2.5-3B (Dense, QKV-Bias) | `HQSP0001` | 3.09B | 6.2 GB | 4.34 GB | 0.44 GB | 233.1 tok/s | `G62` |
| Mistral-7B-v0.1 (Dense, GQA-4) | `HQDN0001/2` | 7.24B | 14.5 GB | 1.75 GB | 0.172 GB | 273.6 / 11.6k\* tok/s | `G61, G67, G69, G76` |
| DeepSeek-R1-8B (Dense, GQA-4) | `HQDN0001` | 8.03B | 16.1 GB | 5.28 GB | 0.226 GB | 154.4 tok/s | `G72` |
| Granite-3.1-1B-A400M (1.5k MoE) | `HQSP0001` | 1.3B | 2.6 GB | 0.46 GB | 0.22 GB | 172.5 tok/s | `G66` |
| Qwen3-Coder-30B-A3B (6.1k MoE) | `HQMOE001` | 30.5B | 61.1 GB | 4.44 GB | 0.195 GB | 154.1 tok/s | `G68` |
| DeepSeek-R1-Llama-70B (Dense) | `HQDN0001/2` | 70.6B | 141.1 GB | 2.55 GB | 0.346 GB | 3.93 tok/s\* | `G69–G72` |
| OpenAI `gpt-oss:20b` (768 MoE) | `HQGOE001` | 21.0B | 42.0 GB | 4.70 GB | 0.241 GB | 221.3 tok/s | `G73` |
| OpenAI `gpt-oss:120b` (4.6k MoE) | `HQGOE001` | 116.8B | 234 GB | 4.15 GB | 0.241 GB | 33.4 tok/s | `G73` |
| **GLM-5.3 (19.2k MoE + MLA + MTP)** | **`HQGLM001/MTP`** | **744B** | **1,488 GB** | **15.49 GB** | **0.267 GB** | **1.79 tok/s†** | **`G74–G75`** |

> \* `DeepSeek-R1-70B` peak is stacked `G70+G71` RAG lookup (`3.93 tok/s`, `0.856 GB/tok`); open-ended 100% lossless speculative decoding (`G72`) reaches `1.27 tok/s`, and 100% resident `p1` (`G69`) reaches `29.48 tok/s`.
> † `GLM-5.3 (744B)` runs end-to-end inside **`15.49 GB` VRAM + `0.267 GB` Host RSS** on a single GPU (`0.469 / 0.627 / 0.883 tok/s` across `p2 / prog / p1`; `2.80×` faster `31.7 s` batched TTFT in `G75-A`), and scales to **`1.595 tok/s` (`0.95 GB/tok`)** / **`1.790 tok/s` (`+12.2%–+12.9%` lossless speedup)** with native `blk.78` MTP (`HQMTP001`, up to `72.2%` greedy acceptance) across `4× RTX 4090` Full Layer-Pipeline at **`0.518–0.555 GB` Host RSS** (`G75-B/C`).

### 5-Line Small-PC CLI & OpenAI Server Quickstart

```sh
# 1. Pack any supported GGUF (Dense, MoE, gpt-oss, or GLM-5.3) + portable tokenizer
python3 -m harpq.cli pack /path/to/model.gguf --output ./model.hq

# 2. Fast hardware SSE4.2 CRC32C & 4096-byte alignment audit
python3 -m harpq.cli model-verify ./model.hq

# 3. Single prompt or persistent OpenAI-compatible HTTP/SSE server under a hard VRAM cap
python3 -m harpq.cli run   ./model.hq --vram 12G --chat --prompt "Explain HARP-Q in 2 sentences."
python3 -m harpq.cli serve ./model.hq --vram 12G --host 127.0.0.1 --port 8080
```

See [`docs/QUICKSTART_SMALL_PC.md`](docs/QUICKSTART_SMALL_PC.md) for native CUDA build commands, `GLM-5.3 (744B)` multi-GPU / native MTP flags, and curl/SSE examples.

---

## Arka plan ve araştırma geliştirme kronolojisi

HARP-Q (Hierarchy-Aware Residual Progressive Quantization), büyük dil modeli ağırlıklarını tek
seferde GPU belleğine yüklemek yerine GPU–RAM–SSD hiyerarşisinde kademeli olarak sunmayı araştıran
bir prototiptir. Ağırlıklar `128 x 128` tile'lara ve sıralı `2+2+2+2` bit residual katmanlarına
ayrılır. Base aşama tek başına hesaplanabilir. Simülatör zaman ve cache bütçesine göre
residual seçimini inceler. Mistral-7B pilotu ayrıca her ileri adımda gerçekleşen önbellek
doluluğuna ve SSD okuma bütçesine göre izin verilen blok profilleri arasında seçim yapar.

Hazır TinyLlama ve Mistral paketleriyle [kendi prompt'undan çevrimdışı üretim](docs/PACKET_PREFILL.md#kendi-metninle-çalıştırma)
yapılabilir. Aynı ağırlık paketi GPU'dayken en fazla sekiz prompt tokenına
uygulanır. Varsayılan decode seridir. Sabit W4 Mistral'da isteğe bağlı
[`--history-verify`](docs/HISTORY_VERIFY32.md), geçmişle eşleşen olası
tokenları aynı paket okumasında birlikte sınar. [Ayrılmış ikinci-aşama RAM'i ve
ortak SSD bütçesi](docs/JOINT_HISTORY.md) ile de kullanılabilir: tek ve çok
konum aynı hassasiyeti ödeyemiyorsa sistem seri devam eder; yalnız doğrulanan greedy
kararları sırasıyla yayımlar. [Sekiz istemlik kontrol](docs/CONFIRM_EIGHT.md)
seri yolu referans alır; özgün model kalitesi ve llama.cpp hızı ayrı sorulardır.
[Kör Mistral karşılaştırması](docs/BLIND_DENSE.md) bu iki soruyu, önceden ayrılmış
altı istemde ve iki bellek bütçesinde ayrı ayrı sınar.
[İsteğe bağlı doğrulamalı açılış](docs/LAZY_OPEN_GATE.md), tüm ağırlık
dosyalarını baştan taramadan istenen paketleri GPU öncesi doğrular.
RTX 4090 Mistral testinde ilk token daha erken, sonraki tokenlar daha geç
geldi. Eski tam tarama varsayılandır.
[Aynı SHA kütüphanesiyle gerçek karşılaştırmada](docs/FAST_EAGER_SHA.md)
isteğe bağlı doğrulamanın ilk-token avantajı 2,47–2,95 saniyeydi;
hızlandırılmış tam tarama her iki bellek bütçesinde dört tokenı daha erken
bitirdi. Tam tarama da üretim sırasında yalnızca gereken paketleri taşır.
Onarılmış Mistral'da [`--embedding-row-index`](docs/ROW_EMBEDDING.md)
500 MiB giriş tablosu yerine yalnız istenen token satırlarını getirir.
Tek istekte [ortak okuma sınırıyla](docs/JOINT_ROW_BUDGET.md) birlikte
kullanıldığında hem bu satırların hem de projeksiyon paketlerinin hizalı
disk maliyeti, o geçişin hassasiyeti seçilmeden hesaba katılır.
Deneysel [`--spread-w6-layers`](docs/LAYER_SPREAD.md) aynı bütçe tüm modeli
W6 yapmaya yetmiyorsa yalnız sığan tam katmanların üçüncü aşamasını getirir.
[`--stream-output-head`](docs/OUTPUT_HEAD.md#gerçek-üretim-üç-kaynağın-ortak-okuma-tavanı)
ile giriş ve projeksiyonlara ek olarak çıkış ağırlıkları da SSD'den
gelir. Mistral-7B'de 500 MiB'lık çıkış matrisi yerine 3 MiB GPU ağırlık
tamponu kullanılır. Tam sözlüğün skoru gerektiği için her ileri geçişte
250 MiB ek okuma ve aktarım yapılır. Bu yol varsayılan değildir.
[Mistral paketleri için isteğe bağlı CUDA çekirdeği](docs/PACKET_KERNEL.md#rtx-4090-sonucu)
aynı ağırlık trafiği ve aynı skorlarla dört tokenlık RTX 4090 pilotunda sıcak
token gecikmesini %5,9–6,6 azalttı. Payda HARP-Q'nun genel çekirdeğidir.
[32 tokenlık doğrulamada](docs/PACKET_KERNEL_32.md#sonuç-16-soğuk-mistral-7b-süreci)
16 soğuk sürecin tamamı sonuç verdi. İki istemde de deneme sırası ters
çevrilerek karşılaştırma tekrarlandı. Aynı hassasiyet ve skorlarla
32. token 2 GiB host sınırında %6,26–7,30, 4 GiB'de %6,79–7,55 daha erken geldi.
[Tek yardımcıyla talep üzerine doğrulama](docs/AUTH_WORKER.md), aynı Mistral
isteğinde seri talep yoluna göre devam tokenlarını %14,8–16,6 hızlandırdı
(gecikmedeki azalma); modelin çıktısı ve SSD–GPU trafik planı değişmedi.
[İki başka istemde 32 tokenlık karşılaştırma](docs/AUTH32.md): ilk tokenı
yardımcılı talep, 32. tokenı hızlandırılmış tam tarama daha erken verdi.
Bu iki açılış biçimi de ağırlıkları GPU'ya gerektiğinde taşır.
[Aynı 16 girdi ve 32 çıktı tokenında llama.cpp karşılaştırması](docs/GGUF_RESPONSE32.md):
iki istemde de Q4_K_M ve Q6_K daha erken bitirdi. Aynı geçmişte özgün
modelin kararlarını da HARP-Q W4'ten daha sık korudular.
Kalibre edilmiş paketi açıkça seçmek için `--model mistral-repaired`
kullanılabilir.
Tek oturumda birden fazla bağımsız `--prompt` verilebilir; `--stream`
her token ID'sini hazır olur olmaz gönderir. [Uzun prompt, model açılış maliyeti
ve llama.cpp karşılaştırma protokolü](docs/PROMPT_SCALING.md).
GPU ve RAM paket saklama alanını bağımsız seçmek için örneğin
`--cache-mib 256 1280` kullanılır. Bunlar toplam süreç belleği değildir.
[İleri geçiş başına SSD okuma sınırı](docs/ALIGNED_READ_LIMIT.md) için
`--aligned-read-budget-bytes 4294967296 --eligible-prefixes 2 3` kullanılır.
RTX 4090'da aynı Mistral-7B paketi ve bu sınırla ilk geçiş W4 çalıştı;
önbellek ısınınca daha büyük RAM bütçesinde W6 sığdı, küçüğünde W4 kaldı.
[32 yeni pencerede bu kararın kalite ve gecikme bedeli](docs/READ_BUDGET_QUALITY.md):
aynı 4 GiB tavanında PPL 204,55 → 39,45; sıcak adım 2,86 → 4,69 s.
Geleneksel Q4_K_M aynı hedeflerde 15,49 PPL verdi (düşük daha iyi).
[Aynı gerçek bayt sayısıyla K/V ağırlıklarının residual'ını erkene almak](docs/KV_SHIFT.md)
ayrı testte PPL'yi 33,45'ten 24,15'e indirdi; pencere eşiğini 23/32 ile
kaçırdı (gereken 24). Varsayılan üretim değişmedi.
[Mistral’ın gerçek SSD erişim izinde](docs/EXTENT_REPLAY.md) sıcak bir geçişin
aynı baytları 25.311 yerine 6.328 okumayla getirildi; yalnız disk deneyinde
süre %24,53 düştü. [Gerçek üretimde isteğe bağlı `--extent-reads`](docs/NATIVE_EXTENTS.md)
aynı skorlarla iki karşılaştırmada sıcak token gecikmesini %12,18 ve %26,52
azalttı. İkinci tekli kontrol daha yavaştı; bunlar tek donanım/prompt sonuçları.
[Gerçek RAM/CUDA sınırları altında Mistral W6, Q6_K ve Q4_K_M karşılaştırması](docs/CONSTRAINED_W6.md).
[32 tokenlık Mistral-7B deneyinde](docs/SUSTAINED_MISTRAL.md) iki RAM bütçesinde
de tüm seçimler yoğun W6 referansıyla eşleşti; geleneksel Q6_K her ikisinde de daha hızlıydı.
[İsteğe bağlı tam FP16 ölçek tablosu](docs/SCALE_TABLE.md) bu Mistral W6
yolunda aynı paket trafiğiyle sıcak token medyanını iki çiftte %8,49 ve %8,08 düşürdü.
Birden çok bağımsız metin hazırsa [`--cohort-width 2` ile aynı ağırlık
geçişini paylaşmak](docs/INDEPENDENT_REQUESTS.md) mümkün. İki Mistral
isteğinde sıcak çıktı başına disk ve H2D yarıya indi; ilk sıradaki isteğin
ilk tokenı gecikti ve iki istekli llama.cpp Q6_K yine daha hızlıydı.
İsteğe bağlı `--compact-ram`, aynı RAM alanında daha fazla temel paket tutar.
[TinyLlama doğruluk testi ve Mistral'da token başına ölçülen %12,06 daha az disk okuması](docs/COMPACT_RAM.md).
[Mistral W6'da token süresi: disk beklemesi, doğrulama ve gerçek GPU kopyaları](docs/MISTRAL_DECODE_PHASES.md).
[`--reuse-stage-source` ile aynı paketleri tekrar dosya açmadan okumak](docs/STAGE_SOURCE_REUSE.md):
Mistral W6'da sıcak token süresi iki ölçüm çiftinde yaklaşık %14 azaldı.
[MoE yönlendirme testi](docs/MOE_ROUTING_PILOT.md): tek token için sekiz
uzmandan ikisinin paketleri yürütüldü. Bu, kontrollü blok testidir;
eğitilmiş Mixtral ile dil kalitesi ölçümü değildir.
[Ayrı doğrulanan uzman paketleri](docs/LAZY_EXPERT_PACKS.md), aynı 24 matrisli
kontrole göre ilk sonuç için soğuk disk okumasını %63,19 azalttı; ikinci
geçişin trafiği değişmedi.
[Mixtral ilk decoder bloğu için çevrimdışı pilot](docs/MIXTRAL_CHECKPOINT_BLOCK.md):
attention, yönlendirilmiş uzmanlar ve GPU KV yolu sentetik kaynakta doğrulandı;
[uzman açılışındaki tam pack taramasını kaldırma](docs/MOE_DEMAND_OPEN.md)
ayrı bir kontroldür. [Eğitilmiş Mixtral ilk shard'ıyla RTX 4090 deneyi](docs/MIXTRAL_PRETRAINED_BLOCK0.md)
dört prefix'te kuantize referansla eşleşti; talep yolunda 19.456 doğrudan okumanın
tamamı beklenen paketlerdi. Bu tek blok sonucudur, tam model üretimi değil.

RTX 4090 sonuçları: [TinyLlama tam model / dört token](docs/STREAMED_TINYLLAMA_PILOT.md),
[Mistral-7B paketli yürütme](docs/MISTRAL_STREAMING_PILOT.md) ve
[native projeksiyon doğrulaması](docs/DEVICE_PROJECTION.md).
Mistral'da [seçici temel paket önbelleği](docs/MISTRAL_BASE_RESIDENCY.md)
256 MiB GPU + 256 MiB RAM ile ısınmış adımlarda doğrudan okumayı %13,26 azalttı.
Bu, [özgün ağırlıklara karşı dil modeli kalitesi](docs/MISTRAL_HELDOUT_QUALITY.md)
ile aynı ölçüt değildir.
[Mistral karma hassasiyet deneyi](docs/MISTRAL_MIXED_PREFIX.md): aynı okuma maliyetinde
16 blokluk seçim düzenli aralık kontrolünden daha düşük, 8 blokluk seçim ise daha yüksek
test kaybı verdi. Adım başına 4 GiB sınırıyla dört token üreten ayrı deney de aynı kayıttadır.
[Sonraki sekiz blok deneyi](docs/MISTRAL_BLOCK_INTERACTIONS.md) ortalama kaybı düşürdü
ama pencere bazında kabul eşiğini geçmedi; bu profil canlı sisteme eklenmedi.
[Aktivasyonla paket seçimi](docs/MISTRAL_CAUSAL_SIGNAL.md): araştırma denetleyicisi
aynı bayt bütçesinde iki farklı gerçek paket dizisini yürütebildi; öğrenilen
prompt kuralı ise ayrı metinde sabit yerleşimden daha iyi kalite vermedi.
Projeksiyon ağırlıkları ihtiyaç anında SSD → RAM → GPU yolundan gelir. Embedding, normlar,
çıktı katmanı ve aktif KV GPU'da kalır. Sayısal eşdeğerlik, BF16 kalite eşitliği veya
başka bir motora karşı hızlanma iddiası değildir.

NumPy uygulaması formatın ve sayısal davranışın taşınabilir referansıdır. C++17 katmanı aynı stage
payload'larını bağımsız olarak decode eder; CUDA doğruluk oracle'ı seçilen residual prefix'i GPU'da
açıp cuBLAS ile hesaplar. İlk batch-one fused GEMV ise FP32 ağırlık oluşturmadan device-resident
int2 code ve FP16 scale verisini doğrudan tüketir. Native runtime ayrıca hizalı, lease tabanlı bir
packet ring; doğruluk-odaklı buffered `pread`; whole-allocation `cudaHostRegister`; async H2D ve
compute-stream event bağımlılığını içerir. Linux'a özgü CPU doğruluk adaptörü, yalnız
`STATX_DIOALIGN` ile bildirilen geometriyi yetkili kabul ederek `io_uring` ordinary
`IORING_OP_READ` işlemlerini `O_DIRECT` ile doğrudan packet-ring slotlarına gönderir. Bu ilk
adaptör fixed-buffer kaydı değildir. `CudaDirectPackFile` köprüsü, aynı okuyucuyu CUDA kaydı
korunan ring'e bağlar; `CudaPacketTransfer` GPU hedefini ve H2D tamamlanmasını birlikte sahiplenir.
Bu doğruluk yolu henüz NVMe throughput veya kopyalama/hesaplama overlap iddiası taşımaz.
Mac sonuçları yalnızca fonksiyonel doğruluk içindir; NVIDIA ve NVMe performans kabul ölçümleri
native Linux hostunda ayrıca yapılır.

## Hızlı başlangıç

Python 3.11+ gerekir. Doğrulanmış bağımlılık `requirements/runtime.lock` içinde sabitlenmiştir.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements/runtime.lock
make test PYTHON=.venv/bin/python
make demo PYTHON=.venv/bin/python
```

Python, C++ ve açık CUDA-skip kontratını birlikte doğrulamak için CMake 3.24+ ile:

```sh
make check PYTHON=.venv/bin/python
```

Codex Desktop'ın bu Mac'teki paketli Python ortamıyla kurulum yapmadan test etmek için:

```sh
make test PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
```

Tek bir NumPy linear katmanını calibration aktivasyonlarıyla quantize edip pack'lemek:

```sh
PYTHONPATH=src python -m harpq quantize \
  --weights weights.npy \
  --activations activations.npy \
  --matrix-id layers.0.attention.query \
  --output artifacts/query.harpq

PYTHONPATH=src python -m harpq inspect artifacts/query.harpq --verify-payloads
PYTHONPATH=src python -m harpq simulate artifacts/query.harpq \
  --capacity-bytes 1048576 --output artifacts/trace.json
PYTHONPATH=src python -m harpq replay artifacts/trace.json
```

Linux host'a geçildiğinde ilk pasif profil ve açıkça sınırlandırılmış aktif profil:

```sh
PYTHONPATH=src python -m harpq profile-host --output artifacts/host.json
PYTHONPATH=src python -m harpq profile-host --active \
  --scratch /path/on/target/nvme --output artifacts/host-active.json
```

Aktif profil 64 MiB RAM copy testi, geçici 256 MiB `fio + io_uring + O_DIRECT` testi ve sistemde
kuruluysa CUDA `deviceQuery`/`bandwidthTest` örneklerini çalıştırır. Geçici fio dizini sonunda
silinir.

## Native doğruluk katmanı

CUDA olmayan bir hostta decoder/oracle ve açık skip testi:

```sh
cmake -S . -B build/native-cpu \
  -DHARPQ_ENABLE_CUDA=OFF -DHARPQ_ENABLE_IO_URING=OFF -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/native-cpu --parallel
ctest --test-dir build/native-cpu --output-on-failure
```

RTX 4090 Ubuntu hostunda kullanılan açık CUDA/io_uring doğrulama yapılandırması:

```sh
cmake -S . -B build/native-cuda \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/native-cuda --parallel
ctest --test-dir build/native-cuda --output-on-failure
```

`HARPQ_ENABLE_CUDA=ON` toolkit bulunamazsa configure aşamasında, çalışan GPU görünmezse test
aşamasında hata verir. `HARPQ_ENABLE_IO_URING=ON`; Linux, liburing ve kullanılan
`io_uring_ring_dontfork`/opcode-probe API'leri yoksa configure aşamasında hata verir. Her iki seçenek
için `AUTO` bağımlılığı keşfeder; `OFF` ilgili test için gerekçeli skip kaydı çalıştırır. CPU CTest
stage codec, packet-ring state machine ve buffered `pread` politikasını ayrı ayrı gösterir.
Dördüncü dilimde eklenen Linux direct-I/O testinin sözleşmesi, canonical padded
pack için `io_uring + O_DIRECT` yolunu buffered `pread` oracle'ıyla fonksiyonel olarak
karşılaştırmak; legacy unpadded terminal tail'i sessizce fallback yapmak yerine açıkça
`buffered-only` olarak sınıflandırmaktır. Beşinci dilim, direct okuyucuyu CUDA registered-ring'e
bağlar. Güncel Linux CUDA-ON test sayısı 20'dir; ortam ve doğrulama kayıtları
`docs/HANDOFF.md` içindedir. Container kontrat testleri kilitli Python/NumPy ortamını kullanır;
C++ okuyucu ve GPU hesap arayüzü çalışma sırasında Python'a bağımlı değildir.
CUDA CTest ayrıca materialize-plus-cuBLAS
oracle'ını, doğrudan-decode fused GEMV'i, registered-ring `pread -> H2D -> stream-wait` zincirini ve
küçük pinned-H2D smoke testini çalıştırır. Yeni köprü testi, direct/pread byte eşleşmesini,
okuyucu/ring yok edildikten sonra lease ömrünü, hata/iptal politikasını ve GPU verisini doğrular.

Gerçek `manifest.json`, `index.bin` ve pack dosyalarını C++ üzerinden hesap yoluna bağlamak için
uygulama hedefini `HARPQ::container_gemv` ile linkleyin:

```cpp
#include "harpq/container_gemv.hpp"

// CUDA device seçimi çağırana aittir. x: in_features elemanlı host FP32 vektör.
harpq::native_runtime::ContainerReader reader("artifacts/query.harpq");
auto result = harpq::native_runtime::RunContainerGemv(
    reader, "layers.0.attention.query", x, 2);  // İstenen prefix: nominal 4 bit.
// result.output, result.effective_prefix ve result.stop birlikte değerlendirilir.
```

Bu senkron batch-one yol SHA-256 doğrulamasından sonra SSD → registered RAM → pooled GPU →
progressive GEMV zincirini çalıştırır. Eksik residual son geçerli prefix'e döner; base veya
metadata hatası işlemi durdurur. Açılışta mevcut pack'lerin tamamı 64 KiB buffer ile hash için
taranır, fakat tamamı RAM'e alınmaz. Varsayılan 64 MiB sınır **her bir paket buffer'ı** içindir;
toplam RAM/VRAM bütçesi değildir. V1'de paket hâlâ matrisin bütün bir stage'idir. Bu arayüz henüz
chunk scheduler, eviction cache, overlap veya gerçek LLM adaptörü değildir. Ayrıntılar:
`docs/FORMAT.md`, D-031 ve `docs/HANDOFF.md`.

Opt-in v2 formatında bir stage, sınırlı boyutlu tile-row chunk'larına ayrılır. Python
`write_chunked_container` ile üretilen dosyalar C++ `ChunkedContainerReader` ve
`RunChunkedContainerGemv` üzerinden hesaplanır; hedef `HARPQ::chunked_container_gemv` ile linklenir.
Tek host/GPU paket slotu kullanılır; yalnız bütün chunk'ları tamamlanan stage sonucu yayımlanır.
Eksik/bozuk isteğe bağlı residual, son tamamlanmış stage'e döner. Varsayılan paket sınırı 256 KiB;
metadata, doğrulama kopyaları ve giriş/çıkış vektörleri bu sınıra dahil değildir.
[V2 API ve format](docs/FORMAT_V2.md), [4090 ölçümleri](docs/HOST_BASELINE.md).

V2 parçalarını çağrılar arasında GPU ve RAM'de tutmak için opt-in `HARPQ::cached_chunk_session` hedefini
linkleyin. CUDA cihazı ve çağıran thread oturum boyunca aynı kalmalıdır:

```cpp
#include "harpq/cached_chunk_session.hpp"

// Paket kapasitesi, GPU bütçesi, normal RAM bütçesi (bayt).
harpq::native_runtime::WeightCacheConfig config{256 * 1024, 2 * 1024 * 1024, 8 * 1024 * 1024};
harpq::native_runtime::CachedChunkSession session("artifacts/query-v2.harpq", config);
auto result = session.Run("layers.0.attention.query", x, 2);
// result.computation: çıktı/prefix/stop; result.counters: bu çağrı; session.Stats(): birikimli.
```

GPU bütçesine sığan sıcak prefix, ağırlıkları SSD'den okumadan ve H2D yapmadan hesaplanır.
`config.ram_cache_bytes` ile normal RAM önbelleği de açılabilir: RAM hit'inde SSD okunmaz,
ancak mantıksal paket baytları tek pinned tampon üzerinden GPU'ya kopyalanır. Kaynak sırası
GPU → RAM → SSD'dir; katmanların bütçeleri ve prefix bağımlılıkları bağımsızdır. Bütçe
yetmezse precision düşürmeden streaming yapılır. Varsayılan retention bütçeleri sıfırdır.
RAM'in tamamı pin edilmez; dahili RAM CRC/codec bozulması fatal hatadır.
Hatalı yürütme sonrası poisoned oturum yeniden kullanılamaz.
Bu özellik tek başına gerçek LLM hızlanması iddiası değildir.
[Cache sözleşmesi](docs/SPEC_WEIGHT_CACHE.md), [RTX 4090 doğruluk ve kurtarma kayıtları](docs/HANDOFF.md).
K8, hata/rollback ve kaynak ömrü testlerini genişletir; v2 stage başlangıç kopyasının ayrı
hesap stream'inden önce tamamlanmasını güvenceye alır. K9'da 1260 deneme / 6300 çağrı doğrulandı.
Sentetik `257x32769`, prefix 4 sıcak tekrarda medyanlar: seri **18,489 ms**, sıfır-cache
**18,452 ms**, 32 MiB GPU cache **1,477 ms**, 32 MiB RAM cache **9,050 ms**.
A/B değişimi kazancı azaltır; 1 MiB bütçelerde bu örnekte hit yoktur ve bazı cache koşulları
sıfır-cache'ten yavaştır. Yaklaşık **113 ms** metadata/SHA/oturum başlangıcı bu çağrı sürelerine
dahil değildir. [Aralıklar, sayaçlar ve sınırlar](docs/HOST_BASELINE.md).

Eşleştirilmiş cache karşılaştırması (Release, CUDA/io_uring ON, G++ 12, SM89):

```sh
.venv/bin/python scripts/benchmark_weight_cache.py --build build/native-cuda \
  --scratch /path/on/target/nvme --output benchmarks/results/cache-sweep
```

`--smoke` yalnız ön doğrulama içindir; çıktı klasörü yeni olmalıdır. Gerçek model/token gecikmesi,
kalite, overlap ve üretim W4/fio/H2D kabul kriterleri bu sentetik ölçümle tamamlanmış sayılmaz.

Varsayılan kapalı host gecikme ayrıştırıcısı da RTX 4090'da doğrulandı. Aynı büyük matrisin sıcak
RAM32 çağrısında ölçümlü 9,213 ms'nin 6,588 ms'si CRC/codec/doğrulama kopyalarını kapsayan
host doğrulama bölgesindedir. Bu, saf H2D veya kernel süresi değildir. Eşleştirilmiş OFF/ON
tarama 1260 deneme / 6300 çağrı içerir; 126 koşul grubundan üçünde ölçüm etkisi %5 sınırını aşar.
[Kapsam ve derleme komutları](docs/SPEC_CACHE_DIAGNOSTICS.md), [bölgeler ve sınırlar](docs/HOST_BASELINE.md).

```sh
.venv/bin/python scripts/profile_weight_cache.py --reference-build build/cache-diag-off \
  --diagnostic-build build/cache-diag-on --scratch /path/on/target/nvme \
  --output benchmarks/results/cache-diagnostics
```

Yukarıdaki CMake yapılandırmasına `-DCMAKE_BUILD_TYPE=Release` ekleyip yeniden derledikten sonra,
CUDA/io_uring **ON** ile eşleştirilmiş 64/256/1024 KiB karşılaştırması:

```sh
.venv/bin/python scripts/benchmark_chunks.py --build build/native-cuda \
  --scratch /path/on/target/nvme --output benchmarks/results/chunk-sweep
```

Ön kontrol için `--smoke` ekleyin; çıktı klasörü yeni olmalıdır. Araç tüm sonuçları NumPy ile
doğrular, başlangıçtaki SHA/metadata taramasını hesap süresinden ayırır ve beş tekrarın aralığını
raporlar. Sentetik tek-matris ölçümüdür; gerçek LLM hızı, cache veya overlap sonucu değildir.

Hedef NVMe üzerindeki **mevcut** bir test klasörünü seçerek gerçek aktarım kayıtlarını scheduler'a
aktarma ve deterministik replay kontrolü (Python'u `-O` ile çalıştırmayın):

```sh
HARPQ_DIRECT_IO_TEST_DIR=/path/on/target/nvme \
  build/native-cuda/native/cuda/harpq_cuda_direct_packet_io_test --json \
  > build/native-service-observations.json
PYTHONPATH=src python scripts/check_native_feedback.py build/native-service-observations.json
```

Üç boyutta üçer sentetik paket aktarımı yapılır: 64 KiB, 256 KiB, 1 MiB fiziksel okuma; her birinde
29 byte padding vardır. `direct-h2d/host-observed-v1` süreleri CRC, host polling/dispatch ve kritik
yolda paket başına `cudaMalloc` maliyetini içerir. Bu kayıtlar format/replay doğrulamasıdır;
kalibre edilmiş production scheduler maliyeti veya bant genişliği kabul sonucu değildir.

Tekrarlı SSD/H2D ve mevcut C++ runtime karşılaştırması için Release build ile:

```sh
.venv/bin/python scripts/benchmark_transfers.py --build build/native-cuda \
  --scratch /path/on/target/nvme --output benchmarks/results/transfer-sweep
```

Komut yalnız kendi 256 MiB geçici test dosyasını oluşturur/siler; var olan dosyalara yazmaz.
Ön kontrol için `--smoke` eklenebilir. Beş tekrarlı ölçüm yöntemi ve karşılaştırma sınırları
`docs/BENCHMARK_PROTOCOL.md` içinde tanımlıdır.

`O_DIRECT` ring ile aynı host-bellek sahipliği modelini kullanan izole H2D denominator'ı:

```sh
build/native-cuda/native/cuda/harpq_h2d_benchmark --json
```

Batch-one doğrudan-decode kernelini aynı launch geometrisine sahip dahili, naive bir static-W4
kernel ile keşif amaçlı karşılaştırmak için:

```sh
build/native-cuda/native/cuda/harpq_gemv_benchmark --json
```

Araç sistem sayfasına hizalı sıradan belleği `cudaHostRegister` ile pinler (ölçülen Ubuntu hostunda
sayfa boyutu 4096 byte), kopyayı CUDA event'leriyle ölçer ve örnek D2H checksum doğrulaması yapar.
H2D çıktısı model throughput iddiası değildir; GEMV karşılaştırmasındaki dahili static-W4 kernel de
üretim/library-parity baseline değildir. Fused GEMV henüz optimize edilmiş static-W4 baseline'a
karşı kabul kapısını geçmiş sayılmaz.

## Tasarım sınırı

Hangi makinede olduğunuzu ve CUDA sürücüsünün o süreçten GPU görüp
görmediğini `PYTHONPATH=src python -m harpq.cli doctor --json` gösterir.
Ubuntu'da `--native-build build/native-cuda` eklenirse Release/CUDA=ON
ayarları ile GEMV/H2D çalıştırılabilir dosyalarının varlığı ayrıca kontrol
edilir. `build-not-inspected` “CUDA kapalı” değildir; `ready-to-run`
da performans eşiğinin geçildiği anlamına gelmez. Komut benchmark başlatmaz
ve dosya sisteminin O_DIRECT desteğine ilişkin aktif bir ölçüm yapmaz.

```text
offline: FP weights -> calibrate -> progressive quantize -> allocate -> aligned pack files
runtime: SSD packets -> host cache -> device cache -> progressive matmul
                             ^             |
                             +-- deadline-aware scheduler + deterministic trace
```

Scheduler trace v2, tamamlanmış runtime transferlerini sıralı `ServiceObservation` kayıtlarıyla
taşır. Referans politika gözlemleri `(service_class, logical_bytes, physical_io_bytes)` tam
bucket'ında tutar ve yeterli örnek olduğunda kayan pencerenin varsayılan p95 değerini kullanır.
`critical_path_us` deadline/score girdisidir; isteğe bağlı I/O ve H2D bileşen süreleri yalnız audit
metadatasıdır ve overlap uydurmak için toplanmaz. Eski trace v1 kayıtları değişmeden okunup replay
edilir.

Araştırma kapsamı ve iddialar için `docs/RESEARCH_PLAN.md`, önceki çalışmalar için
`docs/PRIOR_ART.md`, mimari kararlar için `docs/DECISIONS.md`, makine geçişi için
`docs/HANDOFF.md` dosyalarına bakın.
