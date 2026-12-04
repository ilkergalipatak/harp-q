# G33 — ön kayıt: G32 hibritinin tam Mistral dil kaybı

4 Aralık 2026. İlk belge çekilmeden önce sabitlenecek karşılaştırma. Birincil
soru: G32'deki %8,51 yerel SSE azalmasının **yönü**, yeni belgelerde tam
Mistral-7B-v0.1'in sonraki-token negatif log-olabilirliğine (NLL) taşınıyor mu?
Yüzdelerin eşit olması beklenmiyor. Yeni dosya indirme ve yeniden kalibrasyon yok.

- Kontrol: dondurulmuş G03 maskesi. Hibrit: sıfırdan sayılan çift katmanlarda
  aynı maske, teklerde mevcut G11 LayerBuyer ve eski G03 tabloları. G32'nin
  elenen takas seçicisi değil. Katman başına düşük gate/up ürününün kareleri
  toplamı, yalnız o kolun kendi o ana kadarki gerçek aktivasyonlarından.
  Her token bağımsız; karar verilmeden üst paket okunmaz. Her konumda 84 çift
  ve 133 tek hak, aynı 229.462.016 marjinal bayt. Toplu okunan paketlerin
  birleşimi ve fiziksel baytlar bu mantıksal bütçeden farklıdır.
- Arşivdeki WikiText eğitim kaynağı; “kullanılmamış” burada önceki HARP-Q
  deneylerine göredir, modelin ilk eğitimi hakkında bir iddia değildir. Eski
  dışlama listelerini ve G30/G32 panel mühürlerini yeniden doğrula. Kalan 62
  adaydan aynı hash sırasının ilk 16 belgesini al; ortak makale, 64-token
  pencere çakışması veya yanlış kaynak varsa dur, yedek belge seçme.
- Belge başına ilk 64 token; BOS ekleme, belge birleştirme yok. İlk 63 girdi
  sonraki 63 etiketi tahmin eder (16 × 63 = 1.008). Tam 32 katman, nedensel
  dikkat, FP32 grafik, aynı GGUF ortak ağırlıkları; öğretmen aktivasyonu ve
  gelecek etiketleri seçiciye verilmez. Bu, öğretmen zorlamalı dil puanıdır;
  serbest üretim, hız veya tek-token SSD trafik testi değildir.
- Ana ölçü hibrit eksi sabit ortalama NLL (nat/hedef; negatif iyi).
  PPL = exp(NLL); göreli PPL = exp(ΔNLL) − 1. Belge çiftlerini birlikte
  10.000 kez yeniden örnekle (NumPy default_rng, seed 620433), %2,5 ve
  %97,5 yüzdeliklerini raporla. Güçlü yön kanıtı ancak üst sınır sıfırdan
  küçük **ve** sıralı 8+8 belgenin her iki yarısında ΔNLL negatifse.
  Kaç belgede iyileştiğini de ver. Sonuç olumsuzsa eşiği veya paneli değiştirme.
- Önce iki kolda tüm katman ve paket erişim defterini, kalibre tabloları,
  belge/etiket özdeşliğini, çift maskelerini, pozisyon bütçelerini ve NLL'yi
  ikinci bir hesapla doğrula. Tek kaynak/tek bütçe; bu deney harici motora
  üstünlük, Q1 yeterliliği veya servis performansı göstermeyecek.
