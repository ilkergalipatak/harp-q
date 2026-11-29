# HQRA: yeniden okunan ağırlıkları doğrulamanın maliyeti

Ön kayıt: [dondurulmuş Mistral](ANCHOR_CLOCK.md), yalnız geliştirme
paneli. Önce seri okuyucuda aynı 16-token istemin üç sıcak adımı.
CPU profili doğrudan `readinto`, dosya SHA-256'sı, bloklayan H2D
çağrısının duvar süresi ve geri kalanı ayırır. CUDA olayları 224 fused
projeksiyonun akış aralıklarını ayrıca kaydeder; bunlar CPU sürelerine
eklenmez, yalnız saf kernel veya PCIe süresi değildir.

Mekanizma adayı: ilk okumada bütün dosyanın manifest SHA-256'sı, her
çerçevenin CRC'si, iç SHA'sı, sırası, öncülü ve dolgusu aynen kontrol
edilir. Tekrar okunduğunda ilk kabulde kaydedilmiş **bütün çerçevenin**
SHA-256 değerleri, aynı konum ve aynı kabul edilmiş dosya kimliği
altında karşılaştırılır. Bir ana iş parçacığı ve en çok üç yardımcı.
İlk kabulden önce parçalı kontrole geçme, dosya metadatasına güvenme,
bir sonraki aşamayı önden okuma, GPU'ya denetlenmemiş veri verme yok.
Seri varsayılan değişmez.

Karar **ölçümden önce**: 2 ve 4 GiB cgroup, swap yok, aynı GPU 0 ve aynı
cache kotaları. Kalibrasyon satırı 0 ve 1; 16 giriş, 4 ortak-geçmiş
tahmin, 3 sıcak aralık. Her satır ve bütçede yeni süreçlerde seri/paralel
ve paralel/seri (başlayan sıra satır/bütçeye göre dengelenir): toplam
16 koşu, 8 çift. Asıl A/B'de profiler kapalı. Sekiz çiftin **her birinde**
sıcak medyanda ≥%5 iyileşme, her bütçede ortalama TTFT regresyonu
≤%5, aynı token, doğrudan dosya/H2D planı, aynı gerçek RAM sınırı,
ayrı koşuda ham skor eşliği. Eşik geçmezse bunu olumlu sonuç sayma.
Bu GPU-doğrulamalı **geliştirme** deneyi, Q4_K_M ile eş toplam VRAM
karşılaştırması değildir; resmî istemler açılmaz.

## Seri yolda zaman nereye gidiyor?

Mistral-7B-v0.1'in 32 bloğu, batch 1; aktivasyonlar ve aktif KV GPU'da.
WSL2 Ubuntu 26.04/ext4, fiziksel RTX 4090 **GPU 0**, sürücü 610.88,
Threadripper PRO 9955WX, PyTorch 2.7.1+cu126, fused kitaplık CUDA 12.9/sm_89.
Yalnız HARP-Q karşılaştırıldı. Her ölçüm ayrı süreçte, orijinal checkpoint
ve GGUF dizinleri gizli. Giriş 16 token; ilk geçiş önbellekleri taleple
doldurur; sonraki üç decode çağrısı sıcaktır. Sabit geçmiş, TF32 kapalı.

| Seri profil, üç sıcak adımın ortalaması (ms/token) | 2 GiB host | 4 GiB host |
|---|---:|---:|
| Doğrudan dosya okuma çağrısı | 784 | 417 |
| Aşama SHA-256 kontrolü | 1.756 | 946 |
| Bloklayan aktarım çağrısı, bekleme dahil | 1.479 | 1.070 |
| Kalan duvar süresi | 396 | 357 |
| Toplam | 4.414 | 2.790 |
| Ayrı sayaç: fused projeksiyonların CUDA olay aralıkları | 218 | 147 |

Bu ölçümde en büyük iki kalem paket içeriğinin SHA-256 ile yeniden
doğrulanması ve bloklayan GPU aktarımıydı. Son satır toplama ikinci kez eklenmez.
Her sıcak adımda 2/4 GiB için sırasıyla 517/232 doğrudan aşama okuması,
197 aktarım ve 224 projeksiyon vardı. Okuma WSL sanal blok aygıtından;
fiziksel NAND baytı veya saf SSD servis süresi iddiası yok.

## Zamanlanan 16 koşu

| Süre, seri → dört iş parçacığı | 2 GiB host | 4 GiB host |
|---|---:|---:|
| Sıcak ortalama, s/token (kol başına 12 aralık) | 4,378 → 3,256 | 2,840 → 2,027 |
| Ortalama düşüş | %25,62 | %28,63 |
| Dört eşlenmiş medyanın ayrı ayrı düşüş aralığı | %25,53–25,69 | %27,01–37,14 |
| İlk tokena kadar ortalama, s (kol başına 4 başlangıç) | 11,985 → 12,013 | 12,546 → 12,521 |

İlk token maliyeti pratik olarak değişmedi (+%0,23 / −%0,20).
Seri ve paralel doğrulamada her sıcak adımda okunan dosya baytları
**4.508.975.104 / 2.433.875.968**, H2D her iki bütçede **4.807.000.064 B**.
Soğuk burada **boş uygulama önbelleği** demektir, doğrulanmış soğuk
dosya sistemi değildir. İlk geçiş 5.475.663.872 dosya ve 5.343.543.296
H2D baytı. Dört pozisyonun aynı çıkması tek başına tam skor eşliği değildir.

Cache yerleşimi ne kadar daha iyi olabilir? Yalnız **aynı sıkıştırılmış
matris öneklerini sabit olarak saklama** probleminde iki katmanın alanını
birleştirip önekleri kesirli bile seçmeye izin verdik. Bu iyimser alt
sınırlar 4.507.353.423 / 2.432.456.913 dosya baytı; gerçek yol bunların
yalnız %0,036 / %0,058 üzerinde. Salt aynı öneklerin yerini değiştirmek
burada büyük bir hız kaynağı olamaz. Format değiştirme, farklı aşamalar
saklama, istekleri batch’leme veya aktarımla hesabı örtüştürme bu sınırın
kapsamında değildir.

## Skor ve bütünlük kararı

**İç mekanizma kapısı geçti; dış sistem kapısı sınanmadı.** 8/8 eşlenmiş
medyan önceden belirlenen eşiği geçti. Sekiz **ayrı, zamanlama dışı**
çalıştırmada aynı istemin 19 giriş konumunun 32.000 FP32 skoru, iki
bütçe ve iki yöntem arasında bayt bayt aynı. İki ayrı istem toplam
1.216.000 farklı konum–sözlük karşılaştırması verir (tekrarları yeni
örnek saymadık). KV'siz bağımsız kuantize referansa karşı 38/38 argmax
eşleşti. Azami mutlak logit farkı istemlere göre 0,00001431 / 0,00021625.
Referans, gerçek iki checkpoint shard'ının SHA-256'sını yeniden doğrular;
ortak tensörleri oradan alır, projeksiyonları aynı öneklerden bağımsız
çözüp yoğun PyTorch çarpımıyla hesaplar. Bu, BF16 modelle skor eşliği
veya dil kalitesinde yeni bir iyileşme iddiası değildir.

- Dört iş parçacıklı yolda 2 / 4 GiB için her sıcak adımda **25.240 /
  10.192** bütün çerçeve doğrulandı. Sekiz tanı koşusunun 32 çağrısında
  uygulamanın doğrudan okuduğu bayt ile Linux süreç okuma farkı bire bir aynı.
  Her sınır için ölçülen en büyük zamanlama/tanı süreç-grubu RAM zirvesi
  1.762.402.304 / 3.779.850.240 B. Swap ve limit ihlali yok.
- Negatif kontroller: geçersiz ilk dosya makbuz oluşturamaz; yerleri
  değiştirilmiş iki sağlam çerçeve reddedilir; dört dilimin her birinin
  son baytı denetlenir. Gerçek O_DIRECT/CUDA yolunda sıcak residual'ın
  son baytı bozulduğunda ne H2D ne fused kernel çağrıldı. Dosya onarılınca
  aynı okuyucu kabul edilmiş GPU çıktısını bit düzeyinde tekrarladı.
- Tekrar: [ortak saat düzeni](ANCHOR_CLOCK.md) ve kaynakları gizleyen aynı
  başlatıcı. Önce `--profile-warm` ile satır 0, bütçe başına bir koşu.
  Asıl kronolojik sıra `harpq.anchor_phase.ab_order()`; her çiftte
  `--auth-workers 1` ve `--auth-workers 4` dışında koşullar aynı. Sonra
  bütçe × satır × yöntem için ayrı süreçte `--score-evidence DIR`;
  `replay_anchor_auth_reference.py MODEL PACKS QUALITY TABLE CRC CAL OUT`.
  Son aşama her iki makinede
  `audit_anchor_frame_auth.py ROOT QUALITY MANIFEST TABLE CAL`.
- Kaynak `59244d8`; zamanlama kolu açılırken skor-yazma seçeneği henüz
  eklenmemişti, hiçbir zamanlama koşusunda kullanılmadı. Sabit seçim tablosu
  `c252f0bf93d8dd4539758f1326a1367d1e72458814bedd2b74d92df5f5e1013b`.
  WSL `$r/anchor-phase.FuXhGg`, yerel `build/anchor-phase-FuXhGg`.
  İki makinenin ayrı denetiminden aynı JSON SHA-256:
  `6ff2d16de212b78ad330cc0c8a298da412c5dc3da60407538374c558b45438c7`.
- WSL: 678/678 test geçti. İlk test sürecinin oluşturduğu CUDA bağlamı
  ikinci bir boşluk kontrolünde 772 MiB gösterdi (sınır 768 MiB).
  İlk başarısız test günlüğü korundu. İki fiziksel kontrol aynı kilitli,
  başında boşluğu kontrol edilmiş oturumda çalıştırıldı; eşik değişmedi.
  GPU iş sonunda 386 MiB, %0 kullanım. Mac: 677 geçti, fiziksel GPU
  kontrolü gerekçesiyle atlandı; CTest 13 geçti, 20 platform testi atlandı.

**Sonraki sınama:** aynı kapasite ve paket tablosunda bloklayan aktarım
yerine asenkron H2D, pinned alanın ilk yeniden yazımından önce CUDA
olayıyla güvenli bekleme. İlk aday ikinci tam matris tamponu gerektirmez:
sıradaki projeksiyonun ilk disk okuması ve bütünlük kontrolü ayrı hizalı
alanda yapılabilir. Öneri henüz ölçülmedi. Resmî Q4_K_M zamanlaması için
iki gerçek istemcide de 2.560 MiB **toplam** VRAM sınırı ve özel soğuk
dosya koşulunun yerel Linux'ta kanıtlanması hâlâ gerekli. Seri varsayılanı
değiştirmedik; başka model ailesine geçiş kararı vermedik.
