# Mistral-7B: aynı RAM ve CUDA tahsis tavanları altında üretim

## Deney sözleşmesi

Amaç: tek-token çıkarımında RAM/VRAM kısıtı getirildiğinde paketli W6
ile geleneksel CPU/GPU offload davranışını ayırmak. [Önceki
pilot](PROMPT_SCALING.md) bunu yapmıyordu. Yeni model indirmesi yok.
Mistral-7B-v0.1, kaynak revizyonu `27d67f1b5f57dc0953326b2601d68371d40ea8da`.
Karşılaştırıcı: aynı iki kaynaktan oluşturulan, sabit llama.cpp b6000
Q4_K_M ve Q6_K. W6 ve Q6_K aynı kodlama, aynı fiziksel boyut veya eşit
kalite demek değildir. Hızdan ayrı sekiz sabit validation penceresinde
1.024 hedefin kalite sonuçlarını kullan.

- İki ana zarf: **2 veya 4 GiB** Linux cgroup v2 `memory.max`;
  her ikisinde swap sıfır. Tek kullanıcıya ait geçici servis, her koşuda
  yeni bir cgroup ve özel NVIDIA MPS daemon. GPU: her model sürecinde
  **2.560 MiB CUDA istemci tahsis sınırı**. Aynı model sürecinde 16 MiB
  tahsis et/bırak, 2.561 MiB reddedilmeli, tekrar 16 MiB başarılı olmalı.
  Tüm cihazın fiziksel VRAM'i veya bilgisayarın toplam RAM'i bu sayılar
  değildir. Masaüstü, diğer süreçler ve bazı sürücü/sistem maliyetleri
  bu bütçelerin dışında. `memory.peak` ile bütün servis tepesini ayrıca ver.
- Ölçüm için özel, tek hardlink'li yerel model kopyaları. Her koşu öncesi yalnız
  o kopyalar için fsync + POSIX_FADV_DONTNEED; tüm sayfalarda mincore=0
  doğrulanmalı. Global page cache temizlenmez. Ortak kitaplıklar/OS cache
  ayrı kalabilir. `/proc/self/io:read_bytes` model sürecine atfedilen blok
  katmanı okumasıdır; **NAND trafiği değildir**. HARP-Q kendi direct-read ve
  H2D hesaplarını ayrıca verir.
- Önceden sabitlenmiş validation satırı 0'ın ilk 16 girdi ID'si; üstüne
  **dört greedy token**, tek istek, ısınma yok. HARP-Q 8+8 prefill, W6, GPU
  KV. İki bütçede GPU paket cache 256 MiB; RAM paket cache 256/1.280 MiB.
  4 GiB içinde ayrıca 256 MiB RAM cache kontrolü: değiştirilen değişken
  yalnız paket yerleşimi. Kalite eşiği: 16×32.000 logit dondurulmuş yoğun
  W6'ya rtol=atol=0,002 ve aynı argmax; üç decode adımı da dahil tüm bütçeler
  aynı çıktıyı vermeli. Beklenen 35.328 paket isteği/projeksiyonlar toplamı
  (224 matris) her geçişte doğrulanmalı.
- llama.cpp: Q4 için 14, Q6 için 10 GPU katmanı, CPU mmap + 8 CPU thread,
  256 context, gerçek GPU/CPU model buffer boyutları logdan doğrulanır.
  Bunlar belirtilmiş yerleşimler, her motora özel optimum araması değil.
  İlk token ölçümü çocuk süreç başlatımından; hazır modelden itibaren ve
  sonraki üç token ayrı. OOM veya zaman aşımını başarı satırından çıkarıp
  karşı koşulun kazandığını varsayma. Her nokta keşifsel tek koşu; p95 yok.

## Ölçüm

Ubuntu 24.04.4, kernel 6.11.0-28, Ryzen 9 7950X, RTX 4090 24 GB,
sürücü 580.178.04, toolkit 12.0.140, Torch 2.7.1+cu126, GCC 12.4,
Samsung 980 PRO/ext4. Yedi sınırlandırılmış süreç de dört token üretti.
Aşağıdaki decode sütunları aynı istekteki üç ardışık adımın medyanıdır;
bağımsız tekrar veya servis p50'si değildir. GB ondalıktır.

| Motor | RAM sınırı | İlk token, açılış dahil (s) | Prefill, açılış hariç (s) | Decode (s/token) | Sürece atfedilen okuma (GB/decode token) |
|---|---:|---:|---:|---:|---:|
| HARP-Q W6, RAM cache 256 MiB | 2 GiB | 47,111 | 14,917 | 6,568 | 5,190 |
| llama.cpp Q4_K_M | 2 GiB | 3,423 | 1,086 | 0,619 | 2,446 |
| llama.cpp Q6_K | 2 GiB | 4,571 | 1,650 | 0,993 | 4,046 |
| HARP-Q W6, RAM cache 256 MiB | 4 GiB | 46,996 | 14,975 | 6,605 | 5,190 |
| HARP-Q W6, RAM cache 1.280 MiB | 4 GiB | 47,004 | 14,901 | 6,275 | 4,603 |
| llama.cpp Q4_K_M | 4 GiB | 3,003 | 1,032 | 0,044 | 0 |
| llama.cpp Q6_K | 4 GiB | 4,318 | 1,646 | 0,361 | 0,145 |

4 GiB llama.cpp Q6_K'nin üç decode okuması sırayla 1,715 / 0,145 /
0,112 GB; ilk adımdaki sayfa hataları ve kalan dosya sayfalarının RAM'de
kalması önemlidir. Q4 aynı sınırda prompt sırasında 2,448 GB okudu; **üç
decode adımında** yeni blok okuması olmadı. Bu, soğuk açılışın ücretsiz
olduğu anlamına gelmez. Q6_K GPU/CPU model buffer boyutları 1.706,56 /
3.959,53 MiB; Q4_K_M 1.762,19 / 2.403,18 MiB. CPU değerleri mmap
uzunluğudur, özel fiziksel RAM değildir. Her cgroup kendi tavanına ulaştı;
hiçbirinde OOM kill yok. Limitler için [Linux bellek denetleyicisi](https://docs.kernel.org/admin-guide/cgroup-v2.html)
ve [NVIDIA MPS istemci sınırı](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html).

**HARP-Q kontrolü.** Aynı 4 GiB içinde 1 GiB ek RAM paket alanı her
decode tokenında tam **587.202.560 B (%11,31)** doğrudan okumayı kaldırdı.
GPU isabeti 1.024'te kaldı, RAM isabeti 1.024 → 5.120; ağırlık H2D
iki kolda da **5.294.946.304 B/token**. RAM isabeti SSD'yi kurtarıyor,
GPU aktarımını değil. Üç native koşuda 19×32.000 logit bit düzeyinde
aynı; 16 prompt konumunda yoğun W6 referansına maksimum fark 0,00006485,
16/16 argmax. Aktif KV 4.980.736 B ve tamamen GPU'da. Seçilen önekte
yedi motor/ayar da `[13,13,13,13]` verdi: bu, kalite ölçütü değildir.

**Kalite.** Ayrı, aynı 1.024 hedefte: özgün ağırlıklar 10,8590,
Q4_K_M 10,9499, Q6_K **10,8797**, HARP-Q W6 **12,4062** PPL. Q6_K
540/1.024 doğru top-1, özgün top-1 ile 999/1.024 eşleşme; GGUF
5.942.065.344 B. Tam GPU'da hesaplanan Q6_K kalite puanının hibrit
yerleşimde bit düzeyinde aynı olduğu iddia edilmiyor. Bu sonuçlar
üstünlük göstermiyor; gerçek bellek baskısında da geleneksel yol önde.

**Bir sonraki somut darboğaz:** 1.280 MiB RAM alanının 5.120 sabit
256 KiB yuvasında yalnız 802.263.040 B mantıksal paket var. Aynı
manifestte aynı seçim sırasıyla ve 64 B hizalı değişken uzunluklarla
8.993 base paket sığabiliyor. Katalog hesabı ek 555.233.280 B/token
daha az SSD okuması öngörüyor. Bu, **henüz ölçülmüş kazanç değil**;
RAM yerleşimi gerçekten değiştirildikten sonra aynı zarf, doğruluk ve
negatif bütünlük kontrolleriyle GPU'da sınanmalı. H2D'yi tek başına düzeltmez.

Takip çalışması: [Öngörülen tasarrufun RTX 4090 üzerinde sınanması](COMPACT_RAM.md).

## Tekrar ve iz sürme

Ölçülen kod `6d4c3b6`, deney kökü Ubuntu'da
`/home/ilkergalipatak/harpq-budget.Vff0L5`. Önceki [GGUF derleyici,
ortam ve sabit modeller](PROMPT_SCALING.md#tekrar) kullanılır. Yeni deney
için izinleri 0700 olan `harpq-budget.XXXXXX` biçiminde **ayrı** bir
dizin oluştur; `fixtures/full` içine Mistral'ın `full` dizinini,
`fixtures/q4.gguf` konumuna doğrulanmış Q4_K_M dosyasını kopyala
(`cp -R --reflink=never`; hardlink kullanma). Başka bir iş yükünün
dosyaları üzerinde cache boşaltma işlemi yapma. Q6_K, önceki aynı
yerel F16 dosyasından `llama-quantize F16.gguf "$R/mistral-q6_k.gguf" Q6_K 8`
ile oluşturulur; SHA-256 `e595c7a435895196b611809cdefde636382cc13784599af5280ffd3a66aab0bb`.

```sh
# HARP-Q checkout'undan. R: yeni özel deney kökü; L: önceki llama.cpp kökü (llama/ ve llama-build/).
# PY, LIB, QUALITY için PROMPT_SCALING.md'deki değerler.
g++-12 -O3 -std=c++17 -DHARPQ_SCOPE scripts/llama_prefix_control.cpp \
  -I "$L/llama/include" -I "$L/llama/ggml/include" -L "$L/llama-build/bin" \
  -Wl,-rpath,"$L/llama-build/bin" -lllama -lggml -lcudart -o "$R/prefix-control"
run_arm() {
  systemd-run --user --quiet --wait --pipe --working-directory="$PWD" \
    -p MemoryMax="${1}G" -p MemorySwapMax=0 -p RuntimeMaxSec=240s \
    /usr/bin/env PYTHONPATH=src "$PY" scripts/budget_scope.py --host-gib "$1" \
    --arm "$2" --cache-ram-mib "$3" --name "$4" --root "$R" --library "$LIB" --ids "$QUALITY/protocol/ids.npy"
}
run_arm 2 harp 256 harp2 && run_arm 2 q4 256 q42 && run_arm 2 q6 256 q62
run_arm 4 q6 256 q64 && run_arm 4 q4 256 q44
run_arm 4 harp 1280 harp4 && run_arm 4 harp 256 harp4small
PYTHONPATH=src "$PY" scripts/audit_memory_envelope.py --quality "$QUALITY" --root "$R" --output "$R/audit.json"
PYTHONPATH=src "$PY" scripts/score_llama_control.py --quality "$QUALITY" --exe "$R/prefix-control" \
  --gguf "$R/mistral-q6_k.gguf" --representation q6_k --output "$R/q6-eval" --result "$R/q6-quality.json"
```

Tavan uygulanmıyorsa veri üretmek yerine durulur. OOM/timeout olursa
çalışmayan kolu not et; sabit eşikleri gevşetip aynı deney gibi sunma.
Sınırlandırılmış gözlemler ve manifestten bağımsız trafik denetimi SHA-256
`590e423e918c1320fce441753c1455b693f5d5252e2b946b5ad4c6f7bc3b9d41`;
Q6_K kalite kaydı `e3d54f61b3ec1e8f9a887594bc99cd87ff4158689bc49cbc7ab78cc72ce4a149`.
