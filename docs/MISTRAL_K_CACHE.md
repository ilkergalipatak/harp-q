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
