# Mistral: statik W4'ü geri kuran sıralı paketler

**Ön kayıt — model sonucu okunmadan.** Bu yeni bir deney biçimidir
(`HQRA0001`); mevcut v2 dosyalarını, varsayılan çalıştırıcıyı ya da
önceki başarısızlık ölçütünü değiştirmez. Önceki gram taramasını
uzatmıyoruz. Amaç, bilinen RTN doğruluğunu kaybetmeden isteğe bağlı
2-bit okumayı gerçekten mümkün kılmak; bit ayırma tek başına yenilik iddiası değil.

- 128×128 tile, çıktı satırı boyunca 128 girişlik grup. Tek paylaşılan
  FP16 ölçek: özgün ağırlığın grup absmax/7 değeri. RTN büyüklüğü
  `m=clip(round_even(abs(w)/s),0,7)`. İlk iki bit işaret ve
  `h=m//4`; tek başına büyüklük `4h+1`. Düşük iki bit gelirse
  büyüklük `4h+m%4`: tam statik RTN-W4. Sıfıra yuvarlanan özgün
  negatif ağırlığın işareti de base'dedir. W6/W8 kalan büyüklük
  hatasını sırayla 1/4 ve 1/16 ölçek biriminde [-2,1]'e en yakın
  tamsayıyla düzeltir. Sıfır kodu mevcut; ek ölçek yok.
- Stripe = aynı 128 çıktı satırındaki tüm giriş tile'ları. Her aşama
  kendine ait dosyada, her stripe/aşama kaydı 4 KiB hizalı. Sabit başlık,
  projeksiyon kimliği, başlangıç satırı, sütun sayısı, aşama, önceki
  tam kaydın SHA-256'sı, payload SHA-256 ve CRC32C. Sıfır dolgu denetlenir.
  2-bit kodları, ölçek, başlık/dolgu, dış manifest ve özgün tutulan
  embedding/norm/başlık ayrı sayılacak.
- Aynı doğrulanmış iki shard; 32 katmanın **224** projeksiyonu. Önce
  seri hale getirilmiş W4'ün bağımsız RTN ile **her ağırlıkta** eşliği.
  W2 tek başına yürümeli. GPU'da yalnız gereken sıralı paketler ve bir
  yoğun çalışma matrisi kullanılır. Etkinleştirmeler GPU'da; bu çalışma
  teacher-forced, KV cache ve serbest üretim gecikmesi ölçmez. Buffered
  dosya okuması fiziksel SSD trafiği olarak sunulmayacak.
- Önceden kullanılan, SHA-bağlı WikiText paneli (64×64 hedef);
  özgün ve Q4_K_M kaybı önceki doğrulanmış arşivden. Birincil
  W4 tüm projeksiyonlar. W2/W6/W8 sabit yolları ayrı tanısal noktalar;
  önceden belirlenen tek karma yol attention W6 / MLP W4. Sonuçlara
  bakıp başka yerleşim veya eşik seçme. Her kolun pencere NLL'si, PPL,
  okunan paket ve H2D payload baytları. Q4_K_M'ye karşı pencere kayıp
  farkı: komşu pencere çiftlerini küme olarak yeniden örnekle
  (32 küme, 10.000 çekiliş, PCG64 620300). Tek yönlü %95 üst sınırı
  ≤ln(1,01) ise **bu geliştirme panelinde** %1 PPL toleransı geçildi.
  W6/W8 geçse bile W4 maliyetiyle başarı yazılmaz. İki yeni panel,
  eş bellek, hız ve ikinci makine için [asıl kapı](CROSS_FAMILY_DECISION.md) değişmedi.
