# Mistral-7B: W4 grup toplamını aynı baytla düzeltmek

## Sonuçlar açılmadan sabitlenen deney

Soru: Gerçek Mistral-7B'nin kalibrasyonsuz W4 paketinde 128 girişin
yuvarlama hatası aynı yönde birikiyorsa, ilk aşamayı ya da ölçekleri
değiştirmeden grup toplamını düzeltmek sonraki-token kaybını düşürür mü?
Bu bir yenilik veya üstünlük iddiası değildir.

- Her projeksiyonun 2-bit base kodları ve iki FP16 ölçeği sabit. İkinci
  aşamada her kod en fazla bir adım, aynı grup yönünde, [-2,1] içinde
  değişebilir. Özgün ağırlık ile W4 toplam farkını ikinci aşama ölçeğine
  böl, en yakın tamsayıya (eşitlikte çifte) yuvarla, mümkün adımla sınırla.
  Bu kadar değişikliği ağırlık kare hatasına en az ek maliyetle yap;
  eşitlikte küçük sütun indeksi. Sıfır ölçekte değişiklik yok. Ölçek,
  ek maske, LUT veya başka bir düzeltme taşınmaz. Kaynak ve W4 referansı
  aynı sabit model makbuzuna bağlıdır. Bu yalnız iki aşamalı bir aday
  paketidir; eski W6/W8 residual'ları yeni W4 üzerine takılmaz.
- Bir aday, tek deneme. WikiText-2 **train** üzerinde daha önce dondurulmuş
  [32×64 hedef](KV_SHIFT.md), cal.npy SHA-256
  `e98c37407c1b27a40133f53dcd8a8c74ffc58e69baf595b6f8b1416ad4aad576`.
  Test açılmaz. W4 ve aday tüm 224 projeksiyonda, aynı FP32/TF32 kapalı
  yoğun referansla. Her iki kolun kaybını aynı etiket ve bağımsız FP64
  log-sum-exp ile yeniden hesapla. Adayın eksi W4 farkı ≤−0,05 nat/hedef,
  en az 24/32 pencere kazanımı ve pencere bootstrap %95 üst sınırı <0
  birlikte gerek (10.000 örnek, seed 20261125). Geçmezse aynı veride
  ayar arama; geçerse yeni bağımsız örneklem ve üst aşama onarımı gerekir.
- Kalite kapısından bağımsız olarak iki aşamalı gerçek v2 paketlerini
  yaz/geri oku. Tüm matrislerde base birebir, stage-2 ölçekleri birebir,
  prefix yüklerinin hizalı boyutları eşit olmalı. İlk eğitim penceresinin
  ilk dört konumunu gerçek SSD→RAM→GPU projeksiyonlarıyla tek bir prompt
  olarak çalıştır. Her konumda tüm 32.000 skor ve argmax'ı yoğun adayla
  karşılaştır (atol=rtol=0,002). Bu bir kalite/mekanizma deneyi; yoğun
  ölçümü JIT gecikme, RAM veya VRAM sonucu olarak raporlama.
