# G23 — Mistral üretirken komşu paketleri birleştirmek gecikmeyi azaltıyor mu?

**Karar: çağrı sayısı azaldı; hız eşiği geçilmedi.** Aynı üç geri besleme tokenının medyan ileri geçişi iki bağımsız çiftte %0,412 ve %0,461 kısaldı. Önceden gereken ≥%5 iki çiftte de yok. Birleşik yolu hızlı varsayılan yapmıyoruz. Bu araştırma sürümü yaklaşık **57 saniye/decode adımı** sürdü; etkileşimli sohbet performansı göstermiyor.

**Ölçüm öncesi karar.** [G22](MISTRAL_PAID_EXTENTS.md) kayıtlı izleri yeniden okudu; bu deneyde iz, maskeler ve tokenlar modele girdi olamaz. Aynı split bankası ve ortak projeksiyonlarla [G21'in](MISTRAL_PROTECTED_GENERATION.md) kısa isteği yeniden çalışır. Sınanan tek fark: tekil okuma veya aynı katman, dosya ve karar aşamasında en çok 8 MiB'lik bitişik okuma. İkisinde de aynı zamanlayıcı, alan tahsisi, bütünlük/şekil kontrolleri ve aynı ücretli çerçeveleri kullanma zorunluluğu var. G22'nin hazır maskeleri kullanılmaz.

- WSL2, RTX 4090 GPU 0, eski model/tokenizer ve GPU ayarları; süreç başına 4 GiB host (swap yok) ve 4 GiB GPU ayırıcı sınırı. Host sayfa önbelleği elle temizlenmez; kapı/yükseltme dosyalarında `O_DIRECT`. Her isteğe yeni süreç, boş KV ve aynı başlangıç cache'i ile girilir.
- Önceden sabit sıra: **tekil, birleşik, birleşik, tekil** (iki ters sıra çifti). Prompt batch=1, dört prompt tokenı ayrı; en çok dört yeni token. Birinci token maliyetini sürekli decode'a katma. Başlıca değer: üç gerçek geri besleme adımının (sıfır tabanlı konum 4, 5, 6) süreç içi medyan ileri geçiş süresi. Her iki çiftte ≥%5 azalma yoksa hızlı varsayılan yapma. İki çift kararlı bir p95 veya yayın sonucu vermez.
- Duvar saati ileri geçişi adım girişinden model çıkışı GPU'da tamamlanıncaya kadar; model içi aktivasyon/ürün doğrulaması dahil, son logit/KV özeti ve deney kayıtları hariç. Doğrudan sistem çağrılarında geçen süre de ayrı. Bunlar araçlandırılmış üretim ölçümleri, sohbet sunucusu gecikmesi değil.
- Kabul: Her koşuda yedi maskenin, tüm logit/KV/aktivasyon/ürün özetlerinin ve dört tokenın mühürlü G21 sonucu ile eşleşmesi; her gerçek okumanın orijinal ücretli çerçevelerden yeniden kurulan plana birebir uyması ve toplam baytların değişmemesi gerekir. Eksik, fazla veya kısa okuma reddedilir. Native GGUF değerlendiricisi bu deneyde yeniden zamanlanmaz. Bağımsız 16-belgelik kalite testi ayrı kalır.

## İlk çiftte fiziksel ve sayısal doğrulama

Yeni yedi konum için tekil kolun gate/up doğrudan okuma sayısı her defasında 890; birleşik kolunki sırayla **229, 238, 229, 230, 228, 233, 230**. İndeks dahil, her geçişte iki yol da tam **1.542.426.624 B gate/up** okudu. Ortak projeksiyonların dosyası ayrıca ücretli; ona bu teknik uygulanmadı. G21'in `272, 3607, 354, 272` tokenları, katman tanıkları, 224.000 logit ve 448 K/V tensör görüntüsünün özetleri her iki koşuda da aynıydı.

WSL ve Mac'te aynı iki mühürlü çalışma ayrı ayrı denetlendi. Mac'te yalnız bellek içi bir kopyada, toplam bayt ve çağrı sayısını değiştirmeden bir aralık 4.096 B kaydırılınca denetim durdu. Diğer kontrolde tokenları değiştirmeden bir KV özeti değiştirilince yine durdu. Kanıt dosyaları değiştirilmedi. İlk çiftin sayısal doğruluğu bir hız kararı değildir.

**Ürün için anlamı:** Bu cache düzeninde geri beslenen her token için ortak dosya dahil 2.139.918.336 B teslim ediliyor. Aynı talep korunursa, 5 token/s için yalnız dosya yolunda 10,70 GB/s; 10 token/s için 21,40 GB/s ortalama teslim gerekir (ondalık GB). Bu bir donanım ölçümü veya NAND bant genişliği değil, `bayt/token × token/s` hesabıdır. Çağrı birleştirme baytları azaltmadığından tek başına bu gereksinimi değiştirmez.

## Dört tamamlanmış GPU koşusu

| Süreç sırası | Üç decode adımının medyanı (s) | Sadece gate/up `preadv` medyanı (ms) | Gate/up çağrısı (üç adım) |
|---|---:|---:|---|
| 1 · tekil | 57,351 | 477,0 | 890 / 890 / 890 |
| 2 · birleşik | 57,115 | 331,6 | 228 / 233 / 230 |
| 3 · birleşik | 57,197 | 335,1 | 228 / 233 / 230 |
| 4 · tekil | 57,461 | 481,6 | 890 / 890 / 890 |

Seçili gate/up okumalarının sistem çağrı süresi gözle görülür biçimde kısaldı, ancak tekil yolda bu süre üç decode adımının hiçbirinde **toplamın %0,84'ünü aşmıyordu**. Bu sayaç ortak projeksiyon I/O'sunu, paket doğrulama/açmayı, kopyaları veya GPU hesabını kapsamıyor. Geri kalan zamanın hangi aşamada geçtiği bu ölçümden çıkarılamaz. Gecikme üzerinde yeniden çalışılacaksa, önce bu parçalar birbirini iki kez saymadan zamanlanmalı; aynı paket birleştirme deneyi tekrarlanmamalı.

Dört sürecin tamamında aynı yedi geçiş, G21 ile bit eşit çıktı ve aynı ücretli mantıksal iz. GPU ayırıcısının zirvesi dördünde **2.015.363.072 B**. Takassız 4 GiB host cgroup zirveleri sıra ile 2.584.436.736, 1.799.061.504, 1.792.360.448, 1.767.170.048 B; burada RAM avantajı iddiası yok. Tek makine, tek prompt ve iki sıra çifti: güven aralığı, p95, genel hızlanma ya da harici motor karşılaştırması değil.

WSL `protected-rate.ssFVOD/live-extent.t29urB` altındaki [31 dosyanın SHA-256 listesi](evidence/mistral-live-extent.sha256) kanıt, kod ve G24/G25 faturalarını bağlar. Dört koşunun son denetimi Mac'te ayrı çalıştırıldığında WSL `summary.json` ile **bayt düzeyinde aynı** oldu: `de6118301569f5188c12fd950fa9e80008bf5bff4a95923172026ac3624e1f66`. WSL'de ilgili 9 CPU testi de geçti. Yeni veri indirilmedi.

## Nasıl yeniden çalıştırılır?

G21'in aynı fiziksel banka dizininde ve GPU 0 ortamında, bu sürümden `launch_live_extents.sh`, `run_protected_generation.py`, `live_direct_bank.py` ve `src/harpq/live_extents.py` dosyalarını **yeni, boş** bir sonuç dizinine yan yana koy. [Başlatıcıya](../scripts/launch_live_extents.sh) sırasıyla G21 üretim, G19 fiziksel JIT ve G13 fit dizinlerini ver. Model/config/tokenizer ve eski Python ortamı yerel olmalı; eski G19/G21 kanıtlarının SHA'ları başarısızsa başlatıcı durur. Dört süreci aynı anda çalıştırma; başlatıcı sıra ve bellek sınırlarını uygular.

Hesaptan sonra küçük `{1-single,2-merged,3-merged,4-single}/{split.json,split-trace.json,receipt.sha256}` dosyaları ile G21'in `{split.json,split-trace.json}` dosyaları [son denetçi](../scripts/audit_live_extents.py) için yeterlidir. Repo kökünden `PYTHONPATH=src python scripts/audit_live_extents.py <dört-koşu-dizini> <G21-dizini>`; CUDA, Torch, model, ağ veya yeni veri gerekmez. Denetçi tam durum/çıktı eşliğini ve **her doğrudan çağrının sırasını ve aralığını** kontrol etmeden süreleri karşılaştırmaz.
