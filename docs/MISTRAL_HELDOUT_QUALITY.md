# Mistral-7B: saklı örneklemde temsil kalitesi

25 Kasım 2026. Bu deney `MISTRAL_BASE_RESIDENCY.md` içindeki trafik/gecikme
deneyinden ayrıdır. Soru: mevcut 128×128, group128 paketlerin 4-bit ve 6-bit
prefix'leri, aynı modelin özgün ağırlıklarına göre sonraki-token kaybını ne kadar
değiştiriyor? Karşılaştırma **aynı FP32 hesap** ile yapılır. Özgün depolama
hassasiyetindeki ağırlıklar projeksiyon başına FP32'ye çevrilir; bu, BF16
GPU aritmetiğiyle ölçülmüş bir baseline değildir. Native JIT hız veya bellek
sayıları bu kalite yolundan çıkarılmaz.

Ölçüm öncesi sabitlenen kapsam:

- WikiText-2 raw validation, revision `b08601e04326c79dfdd32d625aee71d232d685c3`,
  yerel parquet SHA-256 `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`.
  Tüm satırlar boş satırlar dahil iki LF ile birleştirilir. Mistral'ın sabit yerel
  tokenizer'ı, BOS/EOS eklemeden ve kesmeden 292.994 ID üretir.
- Sekiz pencere başlangıcı `floor(i*(N-129)/7)`: 0, 41.837, 83.675, 125.513,
  167.351, 209.189, 251.027, 292.865. Pencere 129 ID, giriş ilk 128,
  hedef sonraki 128. Dondurulmuş `ids.npy` SHA-256:
  `93d83e8011f2220de2562489adf81ab507bde3446bbbd2b720045768b5d1a677`.
  Pencereler arası KV/bağlam taşınmaz. Bu 1.024 hedef **tam WikiText PPL değildir**.
- Aynı model makbuzu, 224 projeksiyon, aynı 67 ortak FP32 parametre. Her koşul
  ayrı süreçte. 8×128 tek teacher-forced batch; FP32, TF32 kapalı, eager attention,
  deterministik; KV cache kapalı. Offline oracle tek bir 224 MiB projection tamponu
  kullanır. Özgün checkpoint tekrar kuantize edilmez; W4/W6 yalnız doğrulanmış
  stage'lerden NumPy ile açılır. Kalibrasyon, fine-tune, test split veya yeni indirme yok.
- Bağımsız denetim: 8×128×32.000 FP32 logit saklanır; NumPy FP64 log-sum-exp
  ile **her hedefin** kaybı yeniden hesaplanır ve CUDA cross-entropy ile
  `atol=rtol=2e-5` sınırında eşleşmelidir. PPL, tüm hedeflerin ortalama NLL'inin
  üstelidir. Orijinale göre PPL farkı, doğru top-1 ve top-1 uyumu ayrı raporlanır.
  Eşik sonradan seçilmez; negatif kalite sonucu da raporlanır. GPTQ/RTN,
  benchmark üstünlüğü, uzun bağlam ve bağımsız test başarısı bu deneyin dışında.
