# Mistral: sözlüklerden kazanılan GPU alanını paketlere vermek

## Sonuçları okumadan önce

Tam K öneği, paketli sözlük, aynı 224 projeksiyon, GPU KV. Bir projeksiyonun
doğrulanmış sıkıştırılmış öneği yalnız ilk gerçek istekte RAM veya GPU
yuvasına girer. Yoğun FP32 matris önbelleğe alınmaz. Yuva yoksa her
istekte ext4 O_DIRECT → RAM → GPU. RAM isabetinde disk okuması, GPU
isabetinde hem disk okuması hem H2D yok. İlk erişim daima dosyadan.
Tamamlanmayan önek tam yuva olarak işaretlenmez. Kullanılabilir alan
tekrar getiri oranı (hizalı dosya/gövde) ve isimle sıralanır: önce ortak
RAM yuvaları, sonra 512 MiB ortak GPU yuvası, sonra yalnız büyük kola
800 MiB ek. Her karar sadece sabit manifestten. Küçük kola ait yuvalar
büyük kolda yer değiştirmez. İki yeni süreçte de sözlük yolu **aynı**.

GPU 0, WSL2 ext4. Gerçek cgroup 2/4 GiB, swap=0; RAM paket kapasitesi
384/2304 MiB. İki açık geliştirme girdisi (cal satır 0 ve 1), 16 prefill
tokenı ve 3 ortak-geçmiş sıcak decode. Her bütçe/girdi için küçük-büyük,
ardından büyük-küçük sırası; her kol ayrı süreç, toplam 16 istek, 8 çift.
İlk tur bütçe 2 sonra 4, ikinci tur tersi; satır 1'in sırası satır
0'ın tersidir. Ek ısınma yok. Çalışan modeli ve GPU'yu başka bir
uygulamayla paylaşma. Bu resmi dış motor veya geniş metin kıyası değil.

* Her adımda 32.000 skor: iki kol ve ters sıra birebir, ayrıca bağımsız
  tam-K buffered skorlarına aynı argmax ve atol=rtol=0,002 toleransı.
  Disk ve H2D ilk adımda eşit, her sıcak adımda plandaki ek yuvalar kadar
  (en az 760 MiB) az; farklı RAM yerleşiminden gelen kazanç sayılmaz.
  Isabet ve gerçek transfer tensörleri ölçülür. Çekirdek süreç read_bytes
  ve doğrudan paket faturası ayrıca; VHDX veya fiziksel NAND sayacı değil.
* İlk model kurulumunu, ilk forward'ı ve sıcak adımları ayır. Aynı ortak
  geçmişte her GPU forward + argmax/çıktı hazır olana kadar senkron duvar
  süresi; skorların audit dosyasına yazımı hariç. Sıra-pencere çifti
  başına sıcak üç adımın ortalaması. Geliştirme hız işareti için **sekiz
  çiftin her birinde** büyük kol daha hızlı, her iki host bütçesinde
  ortalama en az %10 daha düşük olmalı. p95 ayrıca betimsel; üç adım
  bağımsız tekrar sayılmaz. Soğuk başlatma üstünlüğü şart değil.
* OOM, tepe aşımı, sayaç farkı ve eksik testler saklanır. GPU paket
  kotası tüm istemci VRAM'i değildir. Native kabul + karşı motorlar
  ayrı; bu çalışma çalışma-zamanı varsayılanını değiştirmez.

**Ayrı tanı (ana saatlere dahil değil):** Ana 16 süreç ve bağımsız
skor referansından sonra her bütçede yalnız büyük önbellek, satır 0,
aynı dört adım. Projeksiyon sınırlarında kasıtlı GPU senkronizasyonu.
Birbirinin üzerine sayılmayan süreler: O_DIRECT aç/oku/kapat,
gövde kopyası ve CRC/SHA doğrulama, diğer yükleme/H2D, matrisin FP32'ye
açılması, doğrusal çarpım ve gerekiyorsa Q/K satır düzeni, modelin geri
kalanı. Paket ve skorlar normal saatle aynı olmalı; tanı zamanlarından
üretim süresi veya bağımsız disk bant genişliği çıkarılmayacak.

**Ayrı kapasite deneyi, ilk tur cgroup zirvelerinden sonra ve yeni
koşul ölçülmeden önce:** İki RAM bütçesinde de normal büyük GPU
kolunda ≥512 MiB cgroup boşluğu görülür ve ana denetim bellek/çıktı
kontrollerini geçerse, mevcut bütün RAM ve GPU yuvalarını aynen koru.
Kalan projeksiyonlar için ≤512 MiB yeni RAM yuvasını en sona ekle; her
iki geliştirme girdisinde birer taze süreç. GPU ve model aynı, hard
RAM/swap değişmez. İlk istek gerçek O_DIRECT okumalı; son üç adımda
H2D değişmemeli, yeni RAM isabetleri kadar doğrudan ve süreç okuması
azalmalı. 4 GiB'de **sıfır projeksiyon dosya baytı** hedef; 2 GiB'de
kalan gerçek dosya ihtiyacını sakla. Tam logits ve cgroup peak/oom
kontrolü zorunlu. Bunlar sonradan belirlenmiş *geliştirme* koşullarıdır,
ek hız iddiası veya bilinmeyen metinlerde doğrulama değildir.

## Sonuç: aynı tam Mistral-7B, farklı paket yerleşimi

WSL2/ext4 (Linux 6.6.87.2), fiziksel RTX 4090 GPU 0, sürücü 610.88,
PyTorch 2.7.1+cu126, TF32 kapalı, batch=1. Önceden doğrulanmış aynı
paketler kullanıldı; yeni ağırlık indirilmedi. Ölçülenler aşağıda
**sıcak decode tokenı başına**. Dosya baytları hizalı projeksiyon
okumaları, H2D ise GPU'ya aktarılan sıkıştırılmış projeksiyon gövdeleri.
Küçük → büyük kol nominal GPU paket kotası 512 → 1.312 MiB; iki kolda
da sözlük sıkıştırılmış. Host sınırı bir istemci cgroup'una uygulanır.

| Host sınırı | Dosya (B/token) | H2D (B/token) | Ortalama (s/token) | Medyan (s/token) | p95 (s/token) |
|---|---:|---:|---:|---:|---:|
| 2 GiB | 3.269.423.104 → 2.444.836.864 | 3.663.396.864 → 2.839.019.520 | 8,530 → 6,225 (−%27,0) | 8,644 → 6,202 | 8,851 → 6,777 |
| 4 GiB | 1.255.456.768 → 429.498.368 | 3.656.908.800 → 2.831.155.200 | 4,569 → 3,600 (−%21,2) | 4,520 → 3,552 | 4,738 → 3,751 |

Her hücrede 12 sıcak adım (iki girdi × iki çalıştırma sırası × üç adım).
Sekiz eşleştirilmiş isteğin tamamında ortalama düştü: 2 GiB'de %24,8–29,9;
4 GiB'de %20,7–21,8. Başlangıçta tüm projeksiyon yuvaları boştu: ilk
forward her kolda dosyadan 4.187.357.184 B okudu, GPU'ya 4.185.391.104 B
gönderdi. Kurulum hariç ilk forward ortalaması sırasıyla 8,522 → 8,493 s
ve 9,384 → 9,410 s; soğuk başlangıçta tutarlı bir kazanç yok. Bunlar
uçtan uca bir sunucunun TTFT veya p95 tahmini değildir.

Her girdide tüm yerleşim ve sıraların dört × 32.000 skor dizisi bit
düzeyinde aynı. KV kullanmadan tam geçmişi yeniden hesaplayan kuantize
referansla tüm argmax'lar aynı; en büyük mutlak skor farkı 0,00001240.
48 sıcak adımın tamamında Linux süreç okuma farkı, hizalı paket baytına
eşitti. İlk adımlarda süreçte paket dışı 0 veya 1.572.864 B de okundu.
Ana deneyde iki host kotasında en yüksek cgroup zirveleri 1.481.961.472 /
3.472.617.472 B; swap, OOM ve memory.events:max sıfır. Bu farklar
fiziksel NAND/PCIe sayaçları değildir.

**Darboğaz.** Ayrı, senkronize tanıda 2 GiB / 4 GiB için sıcak zamanın
sırasıyla %48,5 / %74,3'ü sıkıştırılmış projeksiyonun GPU'da yoğun FP32
açılımındaydı. Paket gövdesinin kopyası ve bütünlük denetimi %32,1 /
%10,5; doğrudan dosya aç/oku/kapat %6,2 / %2,0. Sıradaki kontrollü
deney, aynı kodları ve önekleri koruyarak tek token çarpımını tam FP32
matrisi kurmadan yapmak. Zaman dağılımı yalnız tanı süreçlerine ait;
normal koşunun süresinden bu yüzdeleri çıkarmak bir hız tahmini vermez.

**Ayrı RAM deneyi.** Dört yeni süreçte, GPU yuvalarına dokunmadan aynı
host limitinde boş RAM kullanıldı. 2 GiB'de 16 ek paket demeti
(528.482.304 B) sığdı: sıcak dosya okuması 2.444.836.864 → 1.916.223.488
B/token; 166/224 projeksiyon sıkıştırılmış halde RAM veya GPU'da kaldı.
4 GiB'de 13 ek demet (429.391.872 B) ile 224/224 projeksiyon ilk
kullanımdan sonra iki katmana sığdı: sıcak dosya okuması 429.498.368 → **0**
B/token. Her iki girdi ve üç sıcak adımda süreç `read_bytes` da sıfırdı.
GPU'ya taşınan bayt iki bütçede de kendi ana koluyla aynı kaldı
(2.839.019.520 / 2.831.155.200 B/token). İlk adım hâlâ tüm projeksiyonları
dosyadan okudu; skorlar ana kolla birebir. En yüksek cgroup zirveleri
1.993.424.896 / 3.870.003.200 B, swap/OOM/limit olayı yok. Bu alt deney
bir hız kıyası değil: sıcak dosya erişimini sıfırlamak H2D'yi veya hesap
maliyetini sıfırlamıyor.

## Tekrar denetleme

WSL çalışma dizini: `$r/kcache.lMHFcC`; aynı isimli küçük sonuçların
Mac kopyası: `build/kcache-lMHFcC`. Model kaynakları, paketler ve ham skorlar
Git'te yok. İki kaynak shard'ının sabit revizyonu ve WSL doğrulaması
[kaynak kaydında](DENSE_GRAM_SCREEN.md). Ana koşular için
`scripts/launch_k_cache.py`, bağımsız referans ve ayrı tanı süreçleri
için `scripts/launch_k_cache_followup.py` kullanıldı. Her biri yeni
çıktı dizini gerektirir; mevcut kanıtın üzerine yazmaz. Kayıtlardan
sonuç üretmek için GPU veya model ağırlıkları gerekmiyor:

```sh
run=build/kcache-lMHFcC
export PYTHONPATH=src
python scripts/audit_k_cache.py "$run" build/kanchor-Zb7skB/packs/manifest.json \
  build/anchor-allocate-LRK8uR/panels/cal.npy build/kanchor-Zb7skB/out/decode
python scripts/audit_k_cache_phase.py "$run"
python scripts/audit_k_cache_host.py "$run"
```

Ana rapor SHA-256: `45bf1002e21d726acfdeb14ed0a53736295e4883c7afcc0a2d4412a53cf0f9c8`;
tanı: `4ecc07bdc9213ac67e6191bb135701badd75e3cf37c6e1bd865a7cfe87e1c943`;
ek RAM: `ee03a9e92a62e4f74384d6692080f248708ca28820dd8af437b705fbe18ca71e`.
Üçü de Mac'te yeniden hesaplandığında WSL ile bayt bayt aynıydı. WSL'de
711/711 Python testi geçti. Mac'te 705 geçti, 6 platform testi gerekçeli
atlandı; native CPU tarafında 13 geçti, 20 platform testi atlandı.
Eşit **toplam** VRAM ve dış motor kıyası yapılmadı; [aile değiştirme
ölçütleri](CROSS_FAMILY_DECISION.md) bu sonuçla geçilmiş sayılmaz.
