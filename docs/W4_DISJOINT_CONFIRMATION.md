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
