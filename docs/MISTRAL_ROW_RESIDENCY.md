# Mistral: embedding yerine zorunlu projeksiyonları GPU'da tutmak

Ön kayıt: [önceki doğrulanmış saat](MISTRAL_PACKED_PAGE_CLOCK.md), aynı
model/kanal düzeni/472 sayfalı dinamik kalite politikası, iki metnin aynı
12 ID'si ve canlı KV. Ek indirme yok. Önceki 384/768 MiB host sayaçları ile
yeni süreler kazanç hesabında eşleştirilmez.

- Her iki yerleşim için aynı 4 GiB host cgroup, swap=0, **2.048 MiB**
  kalıcı projeksiyon RAM kotası. Birinci/ikinci GPU koşulu için PyTorch
  allocator tavanı 1.728/3.264 MiB; sabit embedding ile GPU projeksiyon
  kotası 512/2.048 MiB. Host cgroup zirvesi, CUDA ayrılmış ve rezerve
  zirveleri ayrıca ölçülür; eşit tavan eşit fiili tüketim değildir.
- Kontrol: embedding FP32 GPU'da (500 MiB); up düzeltmeleri yalnız
  seçilen sayfalardan. Aday: aynı BF16 kaynaktan geçerli token için
  doğrulanmış tek 8.192 B satır, O_DIRECT → RAM → GPU BF16 → FP32.
  GPU projeksiyon kotasına 496 MiB aktarılır; 4 MiB pay bırakılır.
  İki durumda head ve normlar aynı. Adayın sıralı kontrolü aynı
  sayfaları hesaplar, fakat düzeltme dosyasını bitişik okur.
- Bağımsız yeni süreçlerde bir sıra ve tersi, ikinci turda panel sırası
  da ters. Soğuk ilk dört konum ayrı, sıcak 4..11; batch=1. Her iki
  bütçe/panelde talep yolu kontrolüne göre ortalama ve p95 en az %10
  düşecek mi? Ayrıca eşit yerleşimli sıralı kontrolü her iki metrikte
  geçiyor mu? 8 benzersiz sıcak konum/panel, tanımlayıcı sistem pilotu.
- İlk tokenda tüm yerleşimler boş; tüm çağrılarda gerçek dosya/H2D
  sayacı talep ve tahsis tablosuyla eşleşmeli. Yeni yolların her skoru,
  argmax'ı ve 472'lik tüm sıraları önceki paketli tanıkla bit bit aynı
  olmalı. Yerleşim ek taşıma, eksik çıktı, OOM veya farklı matematikle
  kazanamaz. Soğuk ve sıcak baytlar ayrıdır. Süreler NVIDIA'ya aittir.
