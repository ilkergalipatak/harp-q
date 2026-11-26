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

## RTX 4090 sonucu: %85 kapısı geçmedi

Üç şeklin her bankasındaki bütün satırlar, üç hesap yolunda da bağımsız
tam-sayı referansına **tam eşit** çıktı. Aşağıdaki değerler statik yolun
çarpma süresi / HARP-Q çarpma süresidir (yani HARP-Q'nun göreli verimi).
Payda her tekrarda gerçek Q4_0/Q4_1 CUDA çarpmalarından hızlı olanıdır;
FP32 → Q8_1 hazırlığı bu sütunda yoktur. Her hücrede altı dengeli eşin
medyanı gösterilir.

| Matris (çıktı × girdi) | Aynı matrisi tekrar kullanma | L2'yi aşan dönüşümlü bankalar | Saatleri eşleşen eş sayısı (sıcak / dönüşümlü) |
|---|---:|---:|---:|
| 4096 × 4096 | %5,53 | %12,00 | 5/6 · 5/6 |
| 14336 × 4096 | %3,93 | %11,56 | 5/6 · 4/6 |
| 4096 × 14336 | %3,45 | %11,83 | 5/6 · 4/6 |

Örneğin 4096² sıcak çarpmada medyan cihaz süreleri HARP-Q **90,018 µs**,
Q4_0 **5,170 µs**, Q4_1 **4,982 µs**. Dönüşümlü bankalarda
96,831 / 11,579 / 12,642 µs. Q8_1 hazırlığı dahil tüm kernel süresi
kullanılsa bile altı koşulun medyan verim oranları %3,83–13,09.
Matris dosyası okuma, GPU aktarımı veya model token gecikmesi bu ölçüme
dahil değildir. Gerçek eğitilmiş ağırlıkların kalitesini sınamaz.

**Karar:** 36/36 gözlenen oran 0,85'in altında. Başlangıç/bitiş saatleri
eşleşen 28 eşte aralık 0,0344–0,1303. Her koşulda en az bir eşte saat
değiştiği için önkayıtlı denetçinin altı etiketi de `inconclusive-clocks`;
hiçbir koşul `pass` değil. Saatleri uyuşmayan eşleri çıkarıp yeni bir resmi
sonuç üretmedik. Bu fark üretim W4 yakınlığı iddiasına izin vermiyor.

**Tekrar ve ham iz:** Ubuntu çalışma kökü `harpq-row-clock.psnrkq/w4-next-job`,
ölçüm kaynağı `2ff7a29`; aynı Release b6000 kütüphaneleri, aynı derlenmiş
HARP-Q programı. Paketlenmiş Nsight Systems 2022.4.2.50 ham izi kaydetti
ancak kendiliğinden içe aktaramadı. İlk kare ölçüm **tekrarlanmadı**.
Aynı sürümün `QdstrmImporter` aracı ilk içe aktarmada girdi dosyasını
da değiştirdi (3.834.126 → 3.834.155 B); önceki ve sonraki SHA'lar
`finish_w4_capture.sh` içinde kayıtlı, ham dosyanın değişmediği iddia
edilmiyor. Korunan rapor ve ayrı kopyadan ikinci import, bütün tekil
ölçüm aralıklarında aynı çarpma/toplam sürelerini, saatleri ve kararları
verdi. Kalan iki şeklin ham dosyaları geçici kopyadan işlendi ve asıl
hash'ler önce/sonra aynı kaldı. Yardımcı kaynak `b4738f8`; denetim
`repair-b4738f8/panel/audit.json` SHA-256:
`6be83cba3e53ef7b2f95907e520d61caace6c150888f37dc81aed33fa0508102`.

**Sonraki optimizasyon için tanı (çalışma zamanı sayacı değil):**
Yukarıda zamanlanan `bench` SHA-256
`b9adfa927d2606853c0fa98e685b2e433dfdaee460f55114d5140886b9bc7cb5`.
`cuobjdump --dump-resource-usage`: 40 register, 32 bayt shared,
sıfır stack/local. Genel kernelin SM89 SASS'ında iki hedefe beşer
statik çağrı yeri; paketli PTX'te beş `div.u64` ve beş `div.u32`
yeri var. Bunlar çağrı sıklığı veya toplam sürenin bölmelere atfedilen
oranı değildir. Önce yalnız W4 ve tile/group=128 için sabit geometri ve
iki ordered-stage açma denenmeli; giriş/çıkış FP32, toplama doğruluğu
ve genel geometri kontrolü korunmalı. Yeni yol önce aynı sayısal ve cihaz
izinden, sonra ayrıca gerçek model testinden geçmeden varsayılan olmasın.
