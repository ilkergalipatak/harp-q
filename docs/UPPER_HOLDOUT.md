# Mistral-7B: üst hassasiyetlerin ayrık doğrulaması

## Skorlar açılmadan sabitlenen sözleşme

Tek aile: [değişmemiş dört-aşamalı paket](W4_SUFFIX_REPAIR.md),
SHA-256 `6d579de4e98700c512eba2a7fd5fa1a0b95eeb5722d12a44f9c9b38cdcd7bf2f`.
Yeni eğitim, paketleme veya ölçek seçimi yok. Soru: W4 iyileştirmesinden
sonra W6 ve W8'de gözlenen küçük kalite maliyeti, bağımsız girdilerde
0,05 nat/hedef sınırının altında kalıyor mu?

1. Aynı ham WikiText-2 test token akışını 64 eşit dilime ayır. Her dilimde
   [W4 protokolünün](W4_DISJOINT_CONFIRMATION.md) deterministik merkeze
   yakın seçim kuralıyla 65 ID al. W4 çalışmasının 128 test aralığı ile
   dışladığı 128 eski aralığın **tamamından** en az 64 kullanılmamış
   ID uzaklık bırak. Yeni pencereler en az 64 ID aralıklı ve benzersiz
   olmalı; hiçbir tam 65-ID dizisi ham train akışında bulunmamalı. Bir
   kontrol geçmezse başka pencere denenmez. Bu, ön eğitim verisiyle
   çakışma testi değildir. Başlangıçları ve dosya hash'lerini ilk skor
   alınmadan kilitle.
2. Aynı 64×64=4.096 hedefte eski W6/W8 ve yeni W4/W6/W8. Karşılaştırma
   için ayrıca özgün ağırlıklar (FP32 hesap) ile sabit llama.cpp Q4_K_M
   ve Q6_K. Pencereler bağımsız, KV paylaşılmaz. Tüm FP32 logitleri
   sakla ve FP64 log-sum-exp ile her hedefin kaybını tekrar hesapla.
   Konvansiyonel temsiller aynı fiziksel bayt sayısına zorlanmaz.
3. Her üst prefix için birincil fark: aynı pencerede yeni eksi eski NLL.
   Metin sırasında komşu ikişer pencereyi blok say (32 blok).
   Aynı PCG64(20261125) ile 10.000 blok bootstrap örneği, iki taraflı
   yüzde 2,5/97,5 kantilleri. **İki** üst sınır da ≤+0,05 ve ortalama
   yeni W4 ≥ W6 ≥ W8 olmalı. W6/W8 farkı pozitifse maliyet olarak
   raporla; tolerans üstünlük değildir. Başarısızlıkta aynı veride ayar
   arama veya varsayılan değiştirme.
4. İlk pencerenin dört prompt ve bir teacher-forced decode konumunda
   yeni W4/W6/W8 için ayrı gerçek native paket geçişleri. Sıfır ağırlık
   cache'i; GPU KV'nin önceki dört satırı korunmalı, 224 projeksiyon
   ve her prefix'in beklenen fiziksel/H2D baytları görülmeli. Yoğun
   paket matematiğine göre her 32.000 skorda atol=rtol=0,002 ve aynı
   argmax. Bu çalışma zamanlama deneyi değildir.
