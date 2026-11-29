# Mistral: kayıp iki bit için girdiye bağlı tek yön

## Ölçümden önce: mekanizma ve dil kapısı

Model, eksik 16 Q6 son paketi ve önceki HARP-K önekleri değişmez.
Karşılaştırma tabanı aynı matrislerde ek bayt gerektirmeyen 1,5
dolgusu. Her seçili matriste D = Wtam − W1,5. Kalibrasyonda aynı
1,5-yolunun aktivasyonları X üzerinden E = X Dᵀ. Merkezlemeden,
E'nin en büyük sağ tekil yönü u (işaret: en büyük mutlak koordinat
pozitif), v = Dᵀu. İkisini ayrı FP16 vektörler olarak aynı hizalı
pakete yaz. Dağıtılabilir yaklaşım **(x·v)u**; üçüncü bit paketi,
etiket, test aktivasyonu veya tam matris kullanılmaz. Her matris
için aynı kural; rank, paket listesi veya yön sayısı taranmaz.

- WikiText train'den yeni 32×64 fit, 64×64 mekanizma/dil taraması,
  tohum 620331/620332. Beş eski panel ailesi, eski eğitim ızgarası,
  64 token boşluk ve ortak ardışık 12 token dışlaması. Fit worker
  tarama tokenlarını göremez. Klasik model ve MoE ancak genel yoğun
  Mistral kalite/sistem kapılarından sonra.
- Geliştirme mekanizma koşusu: hedef ölçüm için gerçek tam üçüncü
  paket yalnız tanık olarak okunur; ağda hep 1,5-yolu ilerler.
  Her matris/pencerede aynı X ile tam hedefe kalan karesel hata,
  FP16 yönleri uygulamadan önce/sonra. 8 V ve 8 down ayrı: her
  matrisin 64 pencerede toplam hata oranından kazanım, sonra rol
  medyanı. Her iki rolün medyanında kalan hatanın **en az %5**'i
  gitsin ve tek yönlü %95 alt sınır >0 olsun (ardışık iki pencere bir
  küme, aynı 32 küme tüm matrislerde, 10.000 çekiliş, PCG64 620300).
  Bu mühendislik filtresi, istatistiksel olarak küçük fakat gereksiz
  düzeltmeleri ileri taşımamak içindir. Başlangıç doğrulama metadatası
  dahil hizalı ek dosya ve H2D gövdesinin her biri, 16 tam paketten
  vazgeçerek tasarruf edilen ilgili baytın en fazla %0,5'i olabilir.
- Aynı tarama girdisinin *sonuçlarını bilen* en iyi rank 1, 4, 16, 64
  için çıktı enerjisi tavanlarını da kaydet; bunlar dağıtılabilir aday
  veya sonuca göre yeni rank seçme izni değildir. Merkezsiz Gram
  matrisinin FP64 özdeğerleri, enerjisi ve izi karşılaştırılır.
- Mekanizma geçerse yalnız dondurulmuş rank-1: GPU 0'da tam, eski 2,
  1,5 ve rank-1 dil taraması. Eksik dosyalar kısa kollarda fiziksel
  olarak görünmez. İki kısaltılmış bazın **her birine** göre eşlenik
  NLL farkı üst sınırı <0, tam öneğe göre ≤ln(1,01) olmalı. Ancak
  bundan sonra yeni ve ayrı iki doğrulama korpusuna geçilir. Mekanizma
  geçmezse sadece 1,5 tanık yolunun sahici eşliğini kontrol et;
  rank-1 için dil doğrulaması veya hız testi yok. Yeni indirme yok.
