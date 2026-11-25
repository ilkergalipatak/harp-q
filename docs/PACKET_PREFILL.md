# Paketi prompt satırları arasında paylaşmak

Ölçümden önce sabitlenen kabul: Mistral-7B-v0.1 ve TinyLlama-1.1B, mevcut
global v2, aynı dört prompt ID'si (her modelin kendi eski pilotuyla aynı),
iki aşamalı W4. Token-seri ve dört satırlı prefill. Her (model, mod) için
0/0 ve seçici 256/256 MiB GPU/RAM retention, her koşu yeni süreç ve boş
paket cache'i. Sabit transfer yuvaları bu bütçeye ek. Her dört-token prompt'tan
dört greedy token üret: yedi konumun tüm logitleri ayrı çalıştırılmış sabit
yoğun referansla rtol=atol=0,002 ve aynı argmax. Her adımda bütün projeksiyonlar
ve CUDA KV. İlk token dışındaki üç üretim adımına hızlanma atfetme.

Tüm prefill'de **aynı projeksiyona aynı prefix** uygulanır. Birden fazla
kullanıcı isteğini birleştirme, zamana göre değişen precision, modelin tamamını
GPU'ya yükleme, tensor-core GEMM veya eşzamanlı SSD/GPU pipeline iddiası yok.
Mevcut 256-KiB transfer yuvasındaki ağırlık tek bir paket doğrulaması ve
H2D'den sonra bir CUDA grid'inin satırlarına sunulur; tüm satırlar aynı
residual işlemini birlikte commit eder. Satır sayısı 2..8; tek token eski yol.

- Küçük CTest: 2, 3, 8 satır, kenar dolgusu, dört prefix, geç bozuk residual,
  sıfır retention, tek-token kadar ağırlık/statü aktarımı, bağımsız CUDA çağrı
  kaydı. NumPy toleransı 0,0002. Girdi/çıktı CPU üzerinden dönmemeli.
- Gerçek-model kapısı: gruplanmış prefill'in paketleri/SSD/H2D'si ilk soğuk
  seri adımla eşleşmeli, sonraki üç decode adımının sayaçları seri ile aynı
  olmalı. Tepe aktivasyon çalışma alanını ayrıca ver; aynı **cache bütçesi**
  aynı toplam bellek demek değildir.
- Zamanlama: yalnız Mistral, seçici 256/256 MiB, dört sabit prompt ID'si;
  doğrudan önceki doğrulanmış scalar kitaplığına karşı yeni kitaplık; üç
  eşleşmiş tur, sıralar seri/gruplu, gruplu/seri, seri/gruplu. Ayrı süreç,
  kurulum ve SHA taraması hariç, warm-up=0. Süre: hazır token ID'lerinden ilk
  greedy ID'nin host'ta hazır olmasına kadar. Zamanlamada logit kopyası yok.
  İki uygulamanın ilk tokenı ve prefill sayaçları doğruluk koşusuna uymalı.
  Her turda ≥%20 daha hızlı ve doğruluk kapıları geçerse kısa-prompt hızlı
  yolunu opt-in sakla. Üç turdan p95/p99 veya genel throughput iddia etme.

**Ayrı adaptif mekanizma kontrolü:** önceki sabit mühendislik eşiğini öğrenme
veya yeniden seçme yok. Aynı iki gate penceresinin ilk 17 girdisinde, önce
8 W4 tokenın GPU aktivasyonlarından tek skaler, sonra seçilen üçüncü aşamalar.
Birinci istekte satır sınırı 8 (8+8+1), ikincide 6 (6+2+6+3).
İkinci paketi karar öncesi/sonrası tokenlarla karıştırma. Ağırlık cache'i
oturumda kalsın; KV ve karar her istekte sıfırlansın. Her logit kendi yoğun
referansına, ilk on adım önceki seri native çıktıya, her grup manifestten
öngörülen gerçek bayt ve isabet sayılarına uymalı. Kalite seçicisi hâlâ
reddedilmiş durumdadır; bu kontrol yalnız yürütme/doğruluk içindir.

## Gerçek model çıktıları ve prefill trafiği

Her iki modelde eski seri ve yeni gruplu uygulama iki bütçede de sabit yoğun
referansın dört greedy tokenını bağımsız üretti: Mistral
`[272, 3607, 354, 272]`; TinyLlama `[278, 4046, 29889, 13]`. Sekiz koşunun
her birinde 7×32.000 logit ve her konumda argmax eşleşti. Gruplu yolun en
büyük mutlak farkı sırasıyla 0,00002099 ve 0,00001431. Referans aynı kuantize
ağırlıklardır; bu parite özgün modelin dil kalitesine eşitlik iddiası değildir.

| Model · retention GPU/RAM | Seri SSD (B) | Gruplu SSD (B) | Azalma | Seri → gruplu ağırlık H2D (B) |
|---|---:|---:|---:|---:|
| Mistral · 0/0 | 15.183.380.480 | 3.795.845.120 | %75,00 | 14.832.943.104 → 3.708.235.776 |
| Mistral · 256/256 MiB | 13.673.431.040 | 3.795.845.120 | %72,24 | 14.030.721.024 → 3.708.235.776 |
| TinyLlama · 0/0 | 2.151.153.664 | 537.788.416 | %75,00 | 2.059.371.776 → 514.842.944 |
| TinyLlama · 256/256 MiB | 1.572.732.928 | 537.788.416 | %65,81 | 1.716.720.896 → 514.842.944 |

Değerler dört tokenlık **prompt toplamıdır**, token başına değil. Sonraki üç
tek-token decode adımında eski ve yeni yolun bütün paket sayaçları birebir
eşittir. Sayılan SSD baytı hizalı uygulama okumasıdır; kurulumdaki pack SHA
taraması ve NAND iç trafiği hariçtir. İlk soğuk paket geçişi ortadan kalkmaz.
Saklanan GPU/RAM ağırlık alanı değişmedi; yeni yol daha çok **aktivasyon** alanı
kullanır. Native projeksiyonun tepe geçici alanı Mistral'da 115.204 → 460.804 B,
TinyLlama'da 45.572 → 182.276 B. Bunlar süreç VRAM'i değildir; Torch KV,
ara aktivasyonlar ve sabit ortak tensorlar ayrıca yer kaplar. Modelin yoğun
projeksiyonları native kolda oluşturulmaz. KV SSD'ye yazılmaz.

### İlk token süresi

Mistral, 256/256 MiB, hazır dört ID, ilk greedy token 272. İlk üç eşleşmede
3,35–3,39× hızlanma görüldü. Bu seri sırasında kısa bir CPU doğrulaması da
çalıştığı için aynı protokol, başka proje testiyle çakışmadan, tamamen yeni
süreçlerde yeniden çalıştırıldı. **Ayrı tekrar**:

| Çift | Seri TTFT (s) | Gruplu TTFT (s) | Oran |
|---|---:|---:|---:|
| 1 (seri önce) | 15,883 | 4,783 | 3,321× |
| 2 (gruplu önce) | 16,054 | 4,777 | 3,361× |
| 3 (seri önce) | 15,970 | 4,767 | 3,350× |

Eşleşmiş hızlanma medyanı **3,350×**; her tur önceden konan %20 süre azalması
eşiğini geçti. İki seri de saklandı. Prompt tokenizasyonu, paket kataloğunu
açma, doğrulama taraması ve sabit tensorları GPU'ya taşıma bu TTFT'ye dahil
değildir. Bu tek makine ve kısa prompt için bir sonuçtur; büyük bağlama,
decode hızına veya genel model-serving kazancına taşınamaz.

## Kendi metninle çalıştırma

Ubuntu'da yeni `hq_project_rows` sembolünü içeren CUDA kitaplığı gerekir.
Hazır çalışma dizininde (yeni model veya internet gerekmez):

```sh
cd /home/ilkergalipatak/harpq-prefill.rJEfnc/src
export PYTHONPATH=src HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB=build/cuda/native/cuda/libharpq_torch_projection.so
MODEL=/home/ilkergalipatak/harpq-mistral.1EkKjY
"$PY" scripts/generate_packed.py --model mistral --assets "$MODEL" --library "$LIB" \
  --prompt 'The sky is' --prefix 2 --prompt-rows 8 --max-new-tokens 4
```

TinyLlama için `--model tiny --assets /home/ilkergalipatak/harpq-st.gKCN4t`.
Çıktı JSON: devam metni ve token ID'leri, prompt'un kaç satırlık gruplarla
işlendiği, prompt/decode için ayrı gerçek paket sayaçları. EOS görünce durur.
`--prefix 2` **iki aşama, yani W4** demektir; 1/2/3/4 aşama seçilebilir.
`--prompt-rows 1` seri karşılık, `--budget zero` retention olmadan yürütür.
`--budget` yerine `--cache-mib GPU RAM` ile iki paket havuzu ayrı seçilebilir
(her biri 0–4.096 MiB). Örneğin `--cache-mib 0 256` GPU'da ağırlık cache'i
ayırmaz; geçici GPU ağırlık slotu, hesap, ortak parametreler ve aktif KV
yine GPU'dadır. Özel ayarda JSON sonucu `budget=custom` ve `cache_mib` verir.
Ubuntu'da bu ayar TinyLlama W4 için eski dört ID'yi, decode boyunca 0 GPU ve
3.072 RAM paket isabetiyle üretti. Toplam süreç tavanı ve paket alanı ayrımı
için [W6 bellek deneyi](CONSTRAINED_W6.md).
Komut varsayılan olarak sabit precision kullanır; başarısız öğrenilmiş bir
kuralı etkinleştirmez. Precision bozulmuş veya eksik bir *opsiyonel* pakette
son sağlam aşamaya düşerse sayaçta `fallback_projections` görünür. Zorunlu
base yoksa hata verilir. Varsayılan giriş konumu sınırı 256'dır;
`--context-limit` ve modelin konum sınırından küçüğü geçerlidir. Sessiz
kırpma yoktur. Daha geniş bağlam daha büyük GPU KV ve attention belleği ister.

Bağımsız istekleri **tek açık oturumda** çalıştırmak için `--prompt` tekrarlanır:

```sh
"$PY" scripts/generate_packed.py --model mistral --assets "$MODEL" --library "$LIB" \
  --prompt 'The sky is' --prompt 'Water freezes at' --max-new-tokens 4 --stream
```

`--stream`: her greedy token hazır olunca bir JSON satırı hemen gönderilir
(`event=token`, sıfırdan başlayan `request`, birden başlayan `position`,
`id`). Ardından `event=done` ve `result` içinde birleştirilmiş devam metni
ile trafik gelir. Token parçaları Unicode metinde tek başına doğru
çözülemeyebileceği için ara olaylar ID taşır. `--stream` olmadan eski
tek-istek JSON biçimi korunur (birden çok prompt verilirse istek başına bir
satır). Yalnız model ve sınırlı ağırlık önbelleği paylaşılır; her prompt'un
aktif KV'si ve sayaçları sıfırdan başlar. Bu bir sohbet geçmişi, paralel
batch veya sunucu değildir.

Komut kontrolü: TinyLlama'ya verilen
`A research team tested two ways to load language model weights from disk.`
metni 15 token oldu. Seri ve 8+7 satırlık yollar aynı dört ID'yi
`[450, 937, 1158, 471]` ve aynı devamı (`The first method was`) verdi.
Prompt SSD okumaları 5.367.529.472 → 882.769.920 B; decode sayaçları aynı.
Mistral örneği de beklenen dört ID'yi üretti. Bu iki metin dil kalitesi testi değildir.

## Aktivasyon kararının ortasında paket paylaşımı yok

Aynı 256/256 MiB oturumda 17'şer girdili iki ayrı istek: ilkinde GPU özeti
15,82740 → orta sekiz blok; ikincide 33,20864 → düzenli sekiz blok. Her
istekte karar sekizinci token bitince **bir** FP64 skalerle alındı. İki
isteğin 7 grup geçişinde toplam 25.448.939.520 B hizalı SSD okuması ve
26.207.324.160 B ağırlık H2D ölçüldü. Toplam 1.088.000 logit, 34/34 argmax,
yoğun karşılığa en büyük mutlak fark 0,00013340. Önceki seri native kaydın
mevcut ilk on konumunda en büyük fark 0,00002218. Pozisyonlar arasında
KV sırası korundu. İki farklı kararın çalıştığı kanıtlandı; kullanılan
eşik bir kalite iyileştirmesi değildir.

## Ortam ve tekrar

Ubuntu 24.04, RTX 4090 24 GB (sm_89), sürücü 580.178.04, CUDA toolkit 12.0,
GCC 12.4, Torch 2.7.1+cu126, Samsung 980 PRO NVMe/ext4. Eager FP32,
TF32 kapalı, deterministik algoritmalar, bir istek. İki budget da bilinçli
**yazılım sınırıdır**; bu modelin RTX 4090'a normalde sığmadığı iddia edilmiyor.
Değişken GPU/NVMe yükünde servis p95'i veya en güçlü resident W4'e karşı
üstünlük ölçülmedi. Linux derlemesi ve bağımlılıklar için
[Mistral pilotu](MISTRAL_STREAMING_PILOT.md).

Küçük test ve makine üzerinde tekrar komutları (yukarıdaki dizin ve değişkenlerle):

```sh
ctest --test-dir build/cuda --output-on-failure
"$PY" scripts/check_prefill_bridge.py "$LIB"
"$PY" scripts/check_causal_prompt_policy.py
OLD=/home/ilkergalipatak/harpq-mixed.IZ5ueW/src/build/cuda/native/cuda/libharpq_torch_projection.so
TINY=/home/ilkergalipatak/harpq-st.gKCN4t
SIGNAL=/home/ilkergalipatak/harpq-signal.UUfSZJ
RUN=$(mktemp -d)
for name in tiny mistral; do
  assets="$TINY"; [ "$name" = mistral ] && assets="$MODEL"
  for budget in zero split; do
    for mode in serial group; do
      lib="$OLD"; [ "$mode" = group ] && lib="$LIB"
      "$PY" scripts/run_packet_prefill.py --model "$name" --assets "$assets" \
        --mode "$mode" --budget "$budget" --library "$lib" --output "$RUN/$name-$budget-$mode" || exit 1
    done
  done
done
"$PY" scripts/time_packet_prefill.py --assets "$MODEL" --library "$LIB" --old-library "$OLD" --output "$RUN/time"
"$PY" scripts/audit_packet_prefill.py --root "$RUN" --tiny "$TINY" --mistral "$MODEL" \
  --library "$LIB" --old-library "$OLD" --timing --times-root "$RUN/time" --output "$RUN/audit.json"
"$PY" scripts/check_mistral_signal_stream.py --root "$SIGNAL" --pilot "$MODEL" --library "$LIB" \
  --grouped --output "$RUN/adaptive"
"$PY" scripts/audit_mistral_signal_native.py "$SIGNAL" --grouped "$RUN/adaptive" --output "$RUN/adaptive.json"
```
