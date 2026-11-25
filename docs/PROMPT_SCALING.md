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
