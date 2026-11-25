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
