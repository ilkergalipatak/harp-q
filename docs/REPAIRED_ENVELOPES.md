# Yeni Mistral ailesi: eşit bellek tavanında uçtan uca karşılaştırma

Ölçüm öncesi sözleşme. Yeni dört aşamalı aile ve tüm girdiler sabit.
Eski ailenin zamanlamaları bu sonuç yerine kullanılmaz. Model veya veri
indirilmez. [Üst hassasiyet deneyi](UPPER_HOLDOUT.md) ayrı kalır.

- Aynı [önceki bellek düzeninde](CONSTRAINED_W6.md) tek RTX 4090: Linux
  `memory.max` 2 veya 4 GiB, swap 0; özel MPS istemcisi 2.560 MiB ve
  gerçek tahsis testi. Her koşuda yeni servis, bağımsız tek bağlantılı
  deney dosyaları. Yalnız bu dosyaların sayfalarını soğut ve mincore
  ile doğrula. Diğer GPU hesap süreçleri bitmeden zamanlama başlatma.
- Batch 1, [ayrık üst-test](UPPER_HOLDOUT.md) örnekleminin ilk satırının
  ilk 16 ID'si; iki sekizli grup, sonra üç tekli adım (en çok dört yeni
  greedy token). Erken EOS varsa dört-token zamanlama noktası geçerli
  sayılmaz. Warm-up yok. Motorlar aynı promptu alır; farklı çıktılar
  üretebilir, her native çıktının kendi yoğun kuantize karşılığı gerekir.
- HARP-Q: her ileri geçişte 4 GiB doğrudan ağırlık okuma limiti, yalnız
  W4/W6, 256 MiB GPU ve 256/1.280 MiB kompakt RAM cache, sınırlı READV.
  Beklenti: dar zarfta hep W4, geniş zarfta ilk sekiz konum W4, sonra W6.
  llama.cpp: mevcut Q4_K_M (14 GPU katmanı) ve Q6_K (10), CPU mmap.
  Her zarfta sıra HARP, Q4, Q6 ve sonra Q6, Q4, HARP; önce 2, sonra
  4 GiB. Toplam 12 yeni süreç. Hata, OOM, zaman aşımı veya kayıp tekrar
  saklanır. Başarılı koşuların süresi seçilerek sunulmaz.
- Açılıştan ilk token, hazır modelden ilk token ve üç decode adımının
  medyanı; her iki tekrar ayrı raporlanır. Cgroup tepe belleği, sürece
  atfedilen blok okuması ve HARP-Q paket SSD/H2D sayaçları ayrı.
  Dört token veya iki tekrar p95 ya da servis genellemesi için yetmez.
- Kaliteyi aynı 4.096 sabit hedefte ölç: statik W4, konvansiyonel Q4_K_M
  ve Q6_K [üst-test çalışmasından](UPPER_HOLDOUT.md). Geniş zarf için
  ayrıca ilk 8 pozisyon W4, sonraki 56 W6 olan tam nedensel paket
  matematiği gerekir; saf W6 PPL'si bunun yerine kullanılamaz. Bu
  tarihte eklendiği için karışık-history karşılaştırması ikincildir.
  Üst-test veya gecikme sonucu görülerek yeni bir seçim yapılmaz.
- Aynı gerçek bellek tavanında daha yavaş veya daha kötü bir noktayı
  “Pareto iyileşmesi” diye sunma. İki tekrar arasında tersine dönen hız
  sıralamasını belirsiz olarak kaydet. Gerçek MoE veya ikinci GPU bu
  deney kapsamında doğrulanmış sayılmaz.

**İkincil yerleşim kontrolü (zamanlamalara paralel çalıştırılmaz):**
Üst-testteki konvansiyonel kalite skorları 33 katmanın tamamı GPU'dayken
alındı; hız deneyinde ise Q4 için 14, Q6 için 10 katman GPU'da. Aynı
4.096 hedefi gerçek 14/10 katman yerleşiminde ayrıca puanla. Her iki
yerleşimin kaybını ham skorlardan yeniden hesapla. Zaman tablosuna eşlik
eden konvansiyonel PPL için bu ikinci değeri kullan. Bu ayrı kalite
sürecinde RAM/VRAM tavanı uygulanmadığı açıkça belirtilir; zamanlama
ve bellek kanıtı yalnız sınırlandırılmış gerçek üretim süreçlerinden gelir.
