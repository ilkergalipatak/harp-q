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

## GPU 0 sonucu: sinyal var, iki rolün kapısı birlikte geçilmedi

| Aynı 4.096 yeni train hedefinde, 1,5 dolgusundan kalan çıktı hatası | Öğrenilmiş rank-1 medyanı | %95 alt sınır | Aynı girdiyi bilen rank-1 tavanı |
|---|---:|---:|---:|
| Attention V (8 matris) | %23,79 | %23,23 | %24,25 |
| FFN down (8 matris) | **%4,76** | %4,29 | %5,22 |

Öğrenilmiş yön 16 matrisin tümünde bağımsız metindeki hatayı azalttı.
Bu bir PPL kazanımı değil. Örneğin blok 0 V'de %78,75, blok 3 down'da
yalnız %1,65. FFN-down medyanı %5'ten düşük olduğundan ön kayda göre
iki rol beraber **geçmedi**. Gerçek rank-1 dil/latency koşusu, holdout
ve daha büyük rank seçimi yapılmadı. Aynı test girdilerini önceden
bilen *dağıtılamaz* tavanlar (rank 4/16/64): V %33,28 / %46,98 /
%63,65; down %9,33 / %16,53 / %29,21. Test sonucundan hangi yeni
rankın kullanılması gerektiği çıkarılamaz.

16 yan paket: 458.752 hizalı dosya, 376.832 sıkıştırılmış H2D baytı.
Fit doğrulama kaydı 16.248 B (hizalı 16.384 B) dahil 475.136 dosya
baytı; atlanan paketlere göre dosyada %0,3774, H2D'de %0,2995.
Bayt filtresi geçti. Doğrudan SSD veya zaman ölçümü değil. Gerçek
modeli tam paketle kıyaslama *hedefi* için kullanılan tanık geçişi
bu faturaya dahil bir üretim koşusu değil: tanık üçüncü paketi okur,
ancak ağa 1,5 yolunun çıktısı verilir. Tanık ve üçüncü dosyaları fiziksel
olarak göremeyen 1,5 kolunun 4.096 hedef kaybı bayt bayt eşleşti.
Sabit kamu modeli, WSL2 ext4, RTX 4090 GPU 0, projeksiyon FP32,
TF32/KV kapalı, eğitimde 32×64 ve taramada 64×64, hız ısınması yok.

WSL `$r/krank.kP7yli`, Mac `build/krank-kP7yli`; `d24993d` ön kayıt,
`5c6ec95` GPU/denetim. Mac ve WSL karar dosyalarının SHA-256'sı
`a4730c5ddef3e5381eee047b0723a28e06b990bb3799fcd964b5a4abdbcf7e62`.
WSL'de 705 test geçti. `PYTHONPATH=src python scripts/audit_k_rank.py`
için sırayla deney kökü, seçimin policy.json'u, K manifesti, sonra
anchor-allocate, anchor-causal, causal/confirmation, ktail, kfill panel
dizinlerini ver. Karar: küçük yönleri bu metinde yeniden ayarlamak
yerine **kaliteyi zaten geçen tam K kontrolünün çalışma kümesini** küçült.
