# Mistral: ikinci ağırlık tamponu olmadan aktarım örtüşmesi

Ön kayıt. [Önceki doğrulama kolu](ANCHOR_FRAME_AUTH.md) sabit: iki
kolda da 4 doğrulama iş parçacığı, aynı sıkıştırılmış önekler, aynı
GPU/RAM yerleşimi. Tek müdahale: pinned kaynaktan aynı CUDA akışına
bloklamadan kopyala, kaynağı tekrar yazmadan önce aktarım olayını bekle.
Bir sonraki gerekli projeksiyonun ilk aşaması ayrı hizalı bellekte okunup
doğrulanabilir. Önceden istenmeyen matris okunmaz. Tek GPU ağırlık
tamponu, tek pinned matris ve aynı ayrılmış cache baytları korunur.

- Kalibrasyon satırları 0/1, batch 1, 16 giriş + üç artımlı sıcak çağrı;
  her seferinde yeni süreç, 2/4 GiB cgroup, sıfır swap, BF16 ve GGUF
  kaynakları gizli, GPU 0. Eski bağımsız referans ve tam skorlar
  SHA-256 ile bağlanır. Resmî zamanlama panelleri kullanılmaz.
- Ayrı tanı koşularında gerçek dosya/H2D planı, bütün FP32 skorlar,
  aktif KV, pinned/device/cache alanları ve olayların kapanması
  doğrulanır. Olay GPU'da bitmeden host kaynağını yeniden kullanma,
  bozuk veriyi GPU'ya gönderme, ikinci tam matris ayırma kabul edilmez.
- Zamanlanan çiftlerde tanı kapalı; iki istem ve iki bütçede ters
  sıralı iki tekrar. İlk dört çiftin **her biri** sıcak medyanda en
  az %5 kazanmazsa ikinci turu çalıştırmadan olumsuz kaydet. Geçerse
  sekiz çiftin **her birinde** en az %5 ve her bütçede ortalama ilk
  token süresi regresyonu en çok %5 olmalı. Karar ebeveynin tokenı
  aldığı saatten verilir. WSL sonucu dış Q4_K_M sistem kapısını açmaz.

Ek doğrulama (kısa aday geçerse, uzun çıktıları açmadan önce): aynı
geliştirme satırı 0'da **2 GiB serbest üretim ve 4 GiB ortak geçmiş**,
32 token. Bu iki farklı koşul birbirine karşı hız ölçümü değildir.
Her adımın 32.000 skoru [önceki uzun, KV'siz nedensel referansa](ANCHOR_CLOCK.md)
karşı aynı sabit toleransla denetlenir; her argmax ve beslenen ID,
31 sıcak trafik kaydı, aktif KV boyu, doğrulanan çerçeveler ve kapatılan
DMA olayları izlenir. Bu tanılarda skor saklama maliyeti vardır.

## Kısa zamanlama sonucu — iç karşılaştırma geçti

WSL2 Ubuntu 26.04, ext4 sanal blok aygıtı, fiziksel RTX 4090 GPU 0,
sürücü 610.88, Torch 2.7.1+cu126, aynı CUDA 12.9/sm_89 fused kernel.
Mistral-7B-v0.1, 32 blok, sabit tablo: blok 4 W4, blok 1 W8, kalanlar
W6. Her istek yeni süreçte; önceden doldurulmuş ağırlık cache'i yok,
ilk geçiş taleple doldurur. İstemler yalnız kalibrasyondan. Yeni shard yok.

| Ebeveynin gözlediği süre | 2 GiB toplam host RAM | 4 GiB toplam host RAM |
|---|---:|---:|
| Sıcak ortalama, bloklayan → olaylı (s/token) | 3,264 → 2,237 | 2,050 → 1,402 |
| Ortalama azalma | %31,44 | %31,63 |
| Dört ayrı eşlenmiş medyanın azalmaları | %34,09 / 29,98 / 29,71 / 29,30 | %31,03 / 38,19 / 32,02 / 26,11 |
| Ortalama ilk-token süresi (s) | 11,986 → 11,337 | 12,576 → 12,009 |

Kol ve bütçe başına 4 yeni süreç, toplam 12 sıcak aralık; iki istem ve
iki sıra tekrarı. Başlangıçtaki cache soğukluğu **dosya sistemi soğukluğu**
değildir. İki bütçede sırasıyla 4.508.975.104 / 2.433.875.968 doğrudan
dosya baytı; ikisinde de **4.807.000.064 H2D baytı / sıcak token**.
Soğuk adımda 5.475.663.872 dosya, 5.343.543.296 H2D baytı. Eski ve
yeni yol aynı sayıları verdi. Hız kazancı daha az veri okunmasına bağlı değil.

**Tek-tampon kanıtı.** Hizalı ham dosya alanı 16.056.320 B, tek pinned
ve tek GPU çalışma tamponu ayrı ayrı 59.637.760 B; GPU paket havuzu
536.543.232 B. Host paket havuzu 401.408.000 / 2.414.870.528 B.
Bu rezervasyonlar aynı bütçedeki kontrol ile eş ve toplam istemci VRAM'i
değil. Bir CUDA olayı, kaynak belleğe ilk yeni yazımdan önce beklenir.
H2D ve kernel aynı GPU akışında sırada kalır; iki GPU akışının eşzamanlı
çalıştığını iddia etmiyoruz.

Dört tanı çalıştırmasında eski tam skorlara karşı 38 ayrı konumun
32.000 FP32 değeri bayt bayt aynı; 16/16 çağrıda süreç okuma sayacı
ile doğrudan dosya kaydı eş. Her çalıştırmada 815 kopya ve 815 kaynak
serbest bırakma. Sıradaki zorunlu disk okumasına girildiğinde henüz
tamamlanmamış olaylardan, ilk yeniden yazıma gelene kadar bitenlerin
sayısı / başlangıçta bekleyenler: 2 GiB'de **422/646, 417/639**;
4 GiB'de **283/368, 188/362**. Bu, CUDA işinin CPU'nun dosya okuma ve
doğrulama aralığında ilerlediğini gösterir, tek başına PCIe servis
süresini veya gizlenen nanosaniye miktarını ölçmez.

**Yalıtılmış H2D kontrolü.** Tam modelin sıcak adımındaki 197 kopyanın
gerçek boyutları ve sırasıyla, tek değişmez pinned kaynak ve tek hedef.
Yedi ayrı boyutta D2H dönüşüyle içerik ve kopyalanmayan son ek denetlendi.
Her mod bir tur ısındı, ardından üç tur ölçüldü. Bloklayan kopyalarda
medyan **187,10 ms / 25,69 GB/s**, hepsini kuyruğa verip sonda beklemede
**179,62 ms / 26,76 GB/s**. Dosya okuma, hesaplama ve kaynak içeriği
değişimi bu zamanların dışında. Bu 7,48 ms farkı tek başına tam modeldeki
0,65–1,03 s/token kazancı açıklamaz; kuyrukta beklenen önceki GPU işi,
host çağrıları ve paket hazırlama düzeni ayrıştırılmadan saf bant
genişliği iddiası yapılamaz. Üretim yolunun H2D ≥%80 kapısı sınanmadı.

## 32 tokenlık üretim ve kanıtların tekrar edilmesi

Önceki bağımsız, tüm geçmişi tek seferde çözen kuantize PyTorch
referansına karşı her iki uzun koşu da geçti. 2 GiB serbest üretimde
32/32 seçim aynı; azami mutlak logit farkı **0,00015831**. 4 GiB sabit
geçmişte 32/32 seçim aynı; azami fark **0,00008926**. Toplam 64×32.000
skor sabit toleransla karşılaştırıldı; bu BF16'ya karşı kalite ölçümü
değil. Her iki koşu 47 konumluk KV'yi GPU'da tuttu (12.320.768 B);
her birinde 6.331 aktarımın 6.331'i güvenli kapandı. Süreç okuma
farkları 64/64 adımda dosya kaydına eş. Host tepeleri 1.762.267.136 /
3.778.940.928 B, swap ve cgroup limit ihlali yok. Skorları dışarı alan
bu doğrulama koşularının sürelerini hız sonucu olarak kullanma.

- Runtime `838af9e`, denetim/çalıştırıcı `0ff5331`. WSL
  `$r/anchor-fence.vFlEmh`; Mac `build/anchor-fence-vFlEmh`.
  Çalışan dokuz kaynak dosyasının WSL/Mac SHA-256'ları eş.
  Deneylerin model ağırlıkları, ham skorları ve günlükleri Git'te yok.
- Çevrimdışı, tek GPU UUID'sine maskelenmiş [aynı ortam](ANCHOR_CLOCK.md).
  `scripts/anchor_fence_request.sh` başındaki `FENCE_*` yolları ile
  boş, size ait 0700 çıktı kökü; isimler denetleyiciye göre seçilir.
  Önce her bütçe ve satırda `w-gG-pR G R 4 common fence scores`.
  Sonra `harpq.anchor_fence_grade.design()` sırasıyla
  `rN-gG-pR-ARM G R 4 common ARM clock`; ilk tekrar için denetleyicinin
  `repeat required` kararı zorunlu. Yalnız nihai `passed` sonrasında
  `long-own-2 2 0 32 own fence scores` ve
  `long-common-4 4 0 32 common fence scores`. İsimli çıktıların üzerine
  yazılmaz. GPU seçimi, sanal aygıt ve host sınırı kontrollerini kapatma.
- `audit_anchor_fence.py ROOT PRIOR_AUDIT MANIFEST TABLE CAL`;
  `audit_anchor_fence_long.py ROOT PREVIOUS_LONG_ROOT CAL SHORT_AUDIT_SHA`;
  `audit_anchor_copy_geometry.py CAPTURE PRIOR_AUDIT MANIFEST TABLE`.
  Her iki makinede ham dosyalardan yeniden üretilen aynı SHA-256'lar:
  kısa `17dafb144b2715af7f9d169440214398567caa78ce8037cb8e915fb338a2d83f`,
  uzun `e0eb034aca260362c63ed08b7b86ef5ab337bdb3425461ec63360988c44035df`,
  kopya `8e90ae4beef21976f4436ebf867b2e9cdc7bfcf47c95f0d50fd1e2db2db00fdb`.
- WSL 682/682 Python testi; Mac 681 geçti, fiziksel GPU testi gerekçeli
  atlandı. Mac CTest 13 geçti, 20 platform testi atlandı. GPU negatif
  kontrolleri bozuk residual'ı H2D'den önce reddetti. Dört önekte de
  art arda asenkron projeksiyonlar ve eksik residual sonrası yeniden
  deneme referansla eşleşti.

**Karar:** olaylı aktarım + dört doğrulama iş parçacığını bütçeli dış
karşılaştırmanın adayı olarak sakla; varsayılan kod yolunu değiştirme.
Sonraki ayırt edici deney, bu aynı aday ve Q4_K_M'nin gerçek süreçlerinde
aynı 2.560 MiB toplam GPU tavanı ve soğuk özel dosya koşulunun kanıtı.
WSL sonuçları bu kapıyı açmaz. Yerel Ubuntu SSH bu çalışmada zaman
aşımına uğradı; resmi panel veya yeni model ailesi çalıştırılmadı.
