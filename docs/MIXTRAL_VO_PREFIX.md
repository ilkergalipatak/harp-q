# Mixtral blok 0: V/O residual paketlerinin saklı girdi deneyi

Ön kayıt (sonuçlar görülmeden): kaynak önceki çalışmayla aynı ilk shard ve doğrulanmış
paketler. WikiText-2 **test** bölümünden önceden sabitlenmiş altı sayısal istemin
her birinde [0:4] ve [8:12]. Böylece 12 bağlam, 48 konum; eski Mixtral validation
panelinden hiçbir dört-ID dizisi kabul edilmez. Aynı tokenizer ID'leri Mixtral embedding'iyle
eşlenir. İlk istemin [12:16] kesiti yalnız ısınma içindir; hiçbir ölçüye dahil edilmez.

- Kontrol: tüm projeksiyonlar W4. İki aday: yalnız value (V) ve attention çıkışı (O)
  W6 veya W8; Q/K ve sekiz uzmanın her biri W4. Gate/norm/embedding değişmez.
- Özgün BF16 blokta gerçek BF16 hesapla 3 prefill + 1 decode; KV her bağlamda sıfırlanır.
  Her aday ayrı FP32 yoğun kuantize oracle'a (tek 4-konumlu geçiş), sonra gerçek
  3+1 JIT çıktısına karşı sınanır. Tüm top-2 çiftleri tam, hidden/router/K/V tüm
  elemanları atol=rtol=0,002 içinde olmalı. BF16 eşitliklerinde CUDA'nın seçimi korunur.
- Doğrudan okuma izinde sıra, inode, ofset ve uzunluk yoğun oracle'dan türetilen
  projeksiyon/aşama planıyla uyuşmalı. Uzman ve attention baytları ayrı. İki açık
  uzman oturumu, sıfır isteğe bağlı ağırlık cache'i, GPU'da aktivasyon ve KV.
- Gecikme: izleme kapalı kütüphane, ayrı süreçler; bir ısınma bağlamından sonra
  her kolda aynı 12 bağlam. Üç tur W4/VO6/VO8, VO6/VO8/W4, VO8/W4/VO6.
  CUDA senkronize duvar saati: rotary dahil decoder blok çağrısı; kurulum,
  kanıt toplama, KV kontrolü ve çıktı kopyaları hariç. Her turda prefill ve decode
  medyanı ve W4'e göre eşlenmiş tur farkı. Saat farkı tam-model token süresi değildir.
- İlerleme kararı (her aday bağımsız): 48 konumda en az **4 net daha az** BF16
  uzman-kümesi uyuşmazlığı, toplam hizalı paket baytı artışı **en çok %15**,
  üç turun **her birinde** medyan decode gecikme artışı **en çok %15** ve tüm
  doğruluk denetimleri. Bu bir pilot elemesi; dil kalitesi veya rakibe üstünlük değil.
  Elenen aday bu örneklerde ayarlanmaz. İki aday da geçerse daha az ek bayt gerekene
  öncelik verilir. Varsayılan kuantizasyon politikası değişmez.
