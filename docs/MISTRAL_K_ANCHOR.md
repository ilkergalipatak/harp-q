# Mistral: harici K-kuant ağırlıklarını kademeli okumak

## Ölçümden önce karar kuralı

Bu, yeni bir kuantizerin üstünlüğü değil, daha küçük bir başlangıç
temsilinin kontrolüdür. Sabit GGUF'un kendi ölçek ve kodlarını kullanır.
HQRA/v2 değişmez. Yeni deneysel HQKA0001: 128 satırlık tile şeritleri,
komşu iki 128 sütunluk tile arasında GGML'nin özgün 256'lık ölçek grubu.
İki bitlik aşamalar ayrı hizalı dosyalarda; doğrulanmış ardışık önek
sonunda durulur. Bu kontrol Q4_K'da iki, Q6_K'da üç aşamaya kadardır;
henüz özgün BF16'dan öğrenilmiş üçüncü/dördüncü bir iyileştirme değildir.

1. Aynı yerel Q4_K_M, başka model/veri indirme yok. 224 projeksiyonun
   ve GGUF embedding/çıktı başlığının tüm kod ve ölçek baytları tam
   derinlikte **birebir** geri dönmeli. Her matrisin GPU açılımı,
   sabit llama.cpp C dequantizer'ının tam matris FP32 özetiyle aynı olmalı
   (±0 kanonikleştirilir). Q/K satır permütasyonu açıkça geri alınır.
2. İki önceden belirlenmiş kol: **tam** K öneği ve **kısa** önek.
   Kısa, yalnız 32 Q6_K projeksiyonunun düşük iki bitini istemez;
   GGUF embedding ve başlık ikisinde de tam. Bilinmeyen düşük iki bite
   2, bilinmeyen düşük dört bite 8 konur. Kaynak GGUF ve BF16 shard'lar
   puanlayıcıdan gizlenir. GPU 0'da bir seferde bir projeksiyon açılır.
   Bu geliştirme modeli üretim kernel'i ya da eş-bellek hız kıyası değildir.
3. Önceki iki açık HQRA geliştirme paneli, WikiText ve Shakespeare,
   64×64 gerçek hedef/panel; batch 64, FP32, KV/TF32 kapalı. Bağımsız
   gerçek llama.cpp Q4_K_M'nin aynı pencere NLL'leri değişmeden kullanılır.
   Her panelde eski eşik: eşlenik NLL farkının tek yönlü %95 üst sınırı
   ≤ ln(1,01) (32 komşu pencere çifti, 10.000 çekiliş, PCG64 620300).
   Kısa kol ancak iki panelde de bu eşiği geçer ve dosya/payload baytları
   gerçekten azalırsa sonraki doğrulamaya adaydır. Tam kol da geçemezse
   bit düzeyinde eşlik dil kalitesi diye sunulmaz. Sonuca göre bu panellerde
   yeni bit yerleşimi aranmaz. Kör paneller, serbest decode ve gecikme ayrı.

**Ayrı işlev kontrolü (panel sonucundan sonra, üretimden önce):** Yalnız
iki panelde de kabul edilen tam önek. Mevcut geliştirme istemi (kalibrasyon
satırı 0, ilk 16 ID), serbest ve ortak geçmişte en çok dört greedy token.
Her adımda GPU KV'li artımlı çağrının son 32.000 skorunu aynı girdilerin
KV'siz tam geçmiş tekrarına karşı sınayacağız (aynı argmax,
`atol=rtol=0,002`). Her ileri geçişte yalnız 224 anlık projeksiyon ve
tam önek faturası; kaynak ve eski ağırlık dizinleri görünmez. Önceki
llama.cpp argmax'larıyla farklar ayrıca, yalnız aynı geçmişte raporlanır.
Bu koşu scoreboard'u değiştirmez; eş-bellek hız testi değildir.

## GPU 0: hangi sonuç geçti?

**Tam K-önek iki geliştirme panelinde de %1 PPL toleransını geçti.
Kısa önek yaklaşık %6 daha az projeksiyon baytı kullandı ama iki panelde
de kalite şartını kaçırdı.** Her satır 64 ayrı pencere × 64 etiket; düşük
PPL daha iyi. Üst sınır aday − bağımsız llama.cpp Q4_K_M, nat/hedef;
eşik 0,00995033. Girdi ve etiketler her iki motorda aynı.

| Panel | llama.cpp PPL | Tam önek PPL | Tam üst sınır | Kısa önek PPL | Kısa üst sınır |
|---|---:|---:|---:|---:|---:|
| WikiText | 21,3422 | 21,1708 | −0,004175 | 23,2063 | +0,100986 |
| Shakespeare | 19,0461 | 18,8512 | −0,007084 | 21,5752 | +0,143593 |

Tam öneğin biraz düşük PPL'si **daha iyi bir ağırlık kuantizeri değildir**:
tam önekte kodlar/ölçekler aynıdır. Bu geliştirici PyTorch yolu matrisleri
FP32'ye açıp çarpar; llama.cpp ise kendi yürütme yolunu kullanır. Kısa
önek gerçek bir yaklaşım farkıdır: dış kontrole göre PPL sırasıyla
%8,73 / %13,28 arttı. Aynı panellerde yeni parametre seçilmedi.

| 224 projeksiyon / bir ileri geçiş | Hizalı dosya (B) | Sıkıştırılmış H2D (B) |
|---|---:|---:|
| Önceki kaliteyi geçen HQRA yerleşimi | 5.475.663.872 | 5.343.543.296 |
| Tam K-önek (192 Q4_K + 32 Q6_K) | 4.187.357.184 | 4.185.391.104 |
| Kısa (32 Q6_K projeksiyonunun üçüncü aşaması açılmadı) | 3.935.567.872 | 3.933.732.864 |

Tam kol önceki HQRA'ya göre **%23,53 daha az projeksiyon dosya baytı**
ve **%21,67 daha az projeksiyon H2D baytı** kullanır. Farkın tamamı bit
tasarrufu değildir: HQKA bu kontrolde matris/aşama başına, HQRA ise
stripe/aşama başına hizalanır. Tablo çalışma sırasındaki mantıksal
dosya/aktarılacak gövde sayacıdır, fiziksel NAND/PCIe veya gecikme
ölçümü değil. İlk kurulumda ortakta tam embedding + çıkış matrisi için
ayrıca 181.268.480 dosya baytı ve 65 FP32 norm için 1.064.960 B var;
iki büyük ortak matris GPU'da FP32 olarak kalır. Bir seferde açılan
dense projeksiyon ve geçici tamponlar bu sayılara VRAM olarak eklenmelidir.
Önceki 4 GiB çalışma düzeninin 512+2.304 MiB kalıcı paket kotaları
değişmezse tam K gövdesi için bile kuramsal alt sınır **1.232.601.088 B**
yeniden okuma/tek token: azalan zorunlu bayt tek başına sıcak Q4 hızını
geçtiğimizi göstermez.

### Sayısal eşlik ve gerçek JIT üretimi

- Paketlemede 224 projeksiyonun **6.979.321.856** katsayısının ve
  iki büyük ortak matrisin tam kod/ölçek baytları orijinal GGUF ile
  birebir geri döndü. Her matris için her önekte GGML'nin derlenmiş C
  çözücüsü orijinal GGUF kodlarından ayrı referans üretti. GPU'daki
  **485/485** tam FP32 matris özeti eşleşti (224 projeksiyonda 480,
  iki ortak matriste 5). Bu sayıya tam base'ler de dahil; W2 dil
  kalitesi iddiası değil. Q/K sırası ayrıca iki orijinal shard'dan
  F16'ya çevrilerek gerçek GGUF dönüşümüyle kontrol edildi: 64 matriste
  671.088.640 katsayı, 0 fark. Sıra düzeltmesi yoksa 660.022.542 fark.
- Kaynak GGUF, orijinal shard'lar ve önceki ağırlık kopyaları worker'dan
  gizlendi. Girdi 16 token, batch 1, dinamik KV GPU'da. Serbest üretim
  **[28713, 4397, 28723, 415]**; aynı dört ID ortak geçmişte de çıktı.
  Dördüncü adımda serbest/ortak gerçek girdiler **28723 / 842** idi;
  aynı çıktıyı almak aynı geçmiş kullanıldığı anlamına gelmiyor.
  İki yolda da bağımsız llama.cpp seçimiyle 4/4 eşleşme.
- Sekiz adımın her birinde 224 projeksiyon istendiğinde yüklendi.
  Her adımın 32.000 skoru KV'siz tam-geçmiş tekrarıyla karşılaştırıldı:
  en büyük mutlak fark serbestte 0,00006295, ortakta 0,00001312;
  son aktif KV 4.980.736 B. Puan tekrarının ek I/O'su ayrı tutuldu.
  **Üretim kernel'i değildir:** doğrudan sıkıştırılmış GEMV yok, paketler
  buffered okunur, kalıcı projeksiyon önbelleği yok, hız ölçülmedi.

### Tekrar ve araştırma kararı

- WSL2 Ubuntu, ext4, fiziksel RTX 4090 GPU 0, sürücü 610.88, Torch
  2.7.1+cu126, FP32, TF32 kapalı, ısınma/zaman karşılaştırması yok.
  WSL `$r/kanchor.Zb7skB`; Mac `build/kanchor-Zb7skB`. Hiçbir model
  indirilmedi. WSL'de 693 Python testi geçti. Mac'te 691 geçti, 2 test
  eksik PyTorch/CUDA gerekçesiyle atlandı; CTest 13 geçti, 20 platform testi atlandı.
- `prepare_k_anchor.py SOURCE_GGUF GGML_BASE_SO CRC_SO NEW_PACKS`,
  eski sabit llama.cpp b6000 ağacının `gguf-py` dizini Python yolunda.
  Manifest `046f0355f5fc84ffbdc0cc7ce8c21fa39d60f7fa8471034b618390a62046432b`.
  `verify_k_anchor_source.py ORIGINAL_SHARDS F16_GGUF` yalnız offline
  dönüşüm denetimidir, puanlama worker'ı bu kaynakları görmez.
- `run_k_anchor.py {certify,score,decode} PACKS CRC_SO NEW_OUT PANELS ROOT HIDDEN1 HIDDEN2 HIDDEN3`.
  Her çağrıda aynı tek GPU UUID; bubblewrap'ta salt okunur sistem,
  `--dev-bind /dev /dev --proc /proc --tmpfs ROOT`, sonra yalnız
  venv, CUDA/CRC kütüphaneleri, deney kaynakları, yeni paketler, eski
  kalibrasyon/panel dizini RO; scratch, çıktı ve GPU kilidi yazılabilir.
  HIDDEN yolları BF16, önceki GGUF ve önceki özel ağırlık dizinleridir;
  worker bunlardan biri görünürse durur. Score/decode'da ayrıca
  `--cert CERTIFY/result.json --cert-sha HASH`; decode için kök denetim
  dosyası da RO ve `--gate AUDIT --gate-sha HASH`.
- `audit_k_anchor.py ROOT PREVIOUS_ALLOC_ROOT` ve ayrıca
  `--wire PREVIOUS_WIRE_ROOT` seçenekli ikinci çağrı, model çalıştırmadan
  Mac ve WSL'de aynı SHA-256'ları verdi: kalite
  `bc48d2154ae97a5656a1232783ffc8e5ce60b01ef70825a84d60657c60b3d6e0`,
  üretim `c1a0f08b1e0b2fb55ca711fcbd3c7e71194b82cde8fc84c8c029a97787916adf`.
- **Karar:** Tam K-önek daha küçük, doğru çalışan bir **mekanizma
  kontrolü** olarak tutulur; HARP-Q'nun bağımsız kör kalite adayının
  yerine konmaz. Her Q6 son paketini atmak reddedildi. Sonraki aday
  daha az bitli öneği iyileştirecekse orijinal eğitim girdisinde
  öğrenilmeli, bu iki panelden ayrı veriyle seçilmelidir. Doğru çalışan
  K kontrolü sayesinde ağırlık temsili ile paket yükleme etkisi artık
  ayrı karşılaştırılabilir. Native toplam VRAM / iki bütçeli hız ve
  dolayısıyla sonraki model ailelerine geçiş henüz kanıtlanmadı.
