# Resident 4-bit GEMV: ölçüm öncesi protokol

Eski 0,813× oranının paydası basit bir yerel kerneldi. Bu deney
[H3](RESEARCH_PLAN.md) için batch=1 ile sınırlı yeni bir testtir.
Eğitilmiş ağırlık, model kalitesi, token/s veya GEMM sonucu değildir.

- Pay: mevcut HARP-Q `LaunchProgressiveGemv`, prefix=2, tile/group 128.
  Payda: aynı makinede Release/SM89 derlenmiş llama.cpp b6000
  (`4762ad7316dcdec20016ab5985fb46a27902204d`) CUDA backend'inin
  **Q4_0 ve Q4_1** matris çarpımından daha hızlı olanı. CPU'ya geri
  dönüş yok. FP32 giriş ve çıktı; statik yolun Q8_1 giriş hazırlığı
  çarpma kernelinden ayrı ve ayrıca toplam içinde raporlanır.
- Şekiller (çıktı, girdi): 4096×4096, 14336×4096, 4096×14336.
  Her biri için tek yerleşik matrisin sıcak tekrarı ve ağırlıkların
  toplamı L2'yi aşan dönüşümlü GPU bankaları ayrı. Karede 32, diğer
  şekillerde 8 banka. Her bankada farklı 128-satırlık döngüsel kaydırma;
  aynı bankanın farklı adresle eşlenmesi değil, ayrı fiziksel tahsisler.
  Her formatın gerçek kod ve ölçek baytları ayrıca kayıtlı.
- Deterministik tam sayı tablosu: `w=s*(5*c0+2*c1)`, iki işaretli
  int2 kodu da kullanılır; her 32 ağırlıkta min −8s, max +7s ve s
  ikinin kuvvetidir. Böylece ggml'nin kendi Q4_0 ve Q4_1 kuantizasyonu
  aynı FP32 matrisi kayıpsız temsil etmelidir. Her 32 aktivasyonda
  en büyük mutlak değer 127/128, değerler 1/128'in tam katları ve toplam
  sıfır değil: Q8_1 hazırlığı ile affine düzeltme gerçekten çalışır.
  Üç yolun her çıktı satırı ve bankası aynı bağımsız tamsayı dot
  referansına **tam** eşit olmalıdır. Tolerans ayarlaması yok.
- Her şekil ve çalışma biçiminde altı dengeli sıra; kol değişince
  128 ısınma, sonra 256 GEMV. Yükleme, kuantizasyon ve ilk graph
  capture zamanlamanın dışında. Aynı deney profil aracı olmadan ve
  CUDA/NVTX izleme ile yinelenir. Nsight cihaz olayları, yalnız çarpma
  süreleri ile tüm CUDA kernel sürelerini ayırır. Başlangıç/bitişte
  SM ve bellek saatleri kaydedilir. Eksik kernel, kopya, yabancı GPU
  istemcisi veya farklı saatlerde geçiş iddiası kurulmaz; saati
  sabitlemek için sistem ayarları değiştirilmez.
- Her eşte verim oranı = daha hızlı statik çarpmanın cihaz süresi /
  HARP çarpmanın cihaz süresi. Altı eşin **her birinde** ≥0,85 ve
  doğruluk/saat/iz kontrolleri geçmedikçe o koşul geçmedi. Altı
  koşul ayrı raporlanır; karedeki kazanım diğer şekilleri kapatmaz.
  Profil dışı senkronize duvar süresi ayrıca gösterilir, kernel
  süresinin yerine geçirilmez. Modelin uçtan uca Pareto kapısı ayrıdır.

### Uygulama ve tekrar

Girdi protokolü `fa62606`; Linux yürütücü ve iz denetçisi `2ff7a29`.
Girdi SHA'ları üç tam boyutlu matris için Mac'te hesaplandı; bağımsız
FP64 dot ile satır 0, 127, 128, orta ve son satırda tam eşitlik
doğrulandı. Küçük dikdörtgen bir fixture'da bütün satırlar test edilir.
Mac süreleri ölçüm değildir. 468 Python testi, smoke ve her iki golden
kontrolü geçti. CUDA için `ON`, SM89, G++12 ve Release zorunlu.

```sh
bash scripts/run_resident_w4.sh /home/ilkergalipatak/harpq-scaling.jt8xOD "$PY" "$NEW_EVIDENCE"
PYTHONPATH=src:scripts "$PY" scripts/audit_resident_w4.py "$NEW_EVIDENCE" "$NEW_REPLAY_JSON"
```

İlk komut yeni bir dizin ister. Üç biçimin 256 gerçek GPU çarpması,
statik kollarda ayrıca 256 Q8_1 hazırlığı ve ölçüm aralığında sıfır
kopya doğrulanır. Her kolun öncesi/sonrasında NVML aynı tek hesap
istemcisini göstermelidir; masaüstü grafik yükü tamamen dışlanamaz.
Saat gözlemleri uç noktalardaki eşleşmedir, sürücüde global saat
kilidi uygulandığı iddiası değildir. Bütün donanımlara veya GEMM'e
genellenebilecek bir sonuç için bu mikrodeney tek başına yeterli değildir.
Hata durumunda `link.log`, şekil klasöründeki `plain.err`, `trace.err`
ve Nsight dışa aktarımı korunur. Rapor oluşmadan eşik sonucu yoktur.
