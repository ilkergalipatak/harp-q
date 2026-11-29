# Mistral HQRA0001: tek blok müdahaleleriyle W6 bütçesi

**Ölçüm öncesi kayıt.** Önceki [iki panel](ANCHOR_ALLOCATION.md) kapalıdır.
Bu sefer sinyal yerel matris hatası değil, gerçek son token kaybıdır. Bu bir
eğitim/eleme deneyi; herhangi bir hız, kör test veya Q4'e üstünlük iddiası yok.

1. Sabit WikiText-2 train ve tokenizer. 32 fit ve 64 bağımsız doğrulama
   penceresi × 64 hedef. PCG64 620304/620305, önceki HQRA girişleriyle ve
   iki yeni küme arasında ortak 12-token dizisi yok. Önceki düzenli train
   pencereleri için 1/512 ızgaradaki merkezleri, önceki HQRA kalibrasyonunu
   ve 64 token kenar payını dışla. Pencereler ve betikler puanlamadan önce mühürlenir.
2. Aynı 32 katman, 224 projeksiyon. Sabit W6 ve 32 tek blok W6→W4, 32 tek
   blok W6→W8. Bir blok müdahalesi o bloktaki **yedi** matrisi kapsar; diğer
   31 blok W6. Aynı 32×64 sonraki-token NLL, KV yok, TF32 kapalı, GPU 0.
   Hesabı hızlandırmak için bağımsız koşullar batch'te gruplanabilir: ağırlıklar
   yine diskten, bir seferde bir projeksiyon. Sabit W6, W4-blok 0, W8-blok 31
   olağan tek-politika yoluyla tekrar koşulacak; her pencere NLL farkı ≤0,0001 nat.
3. **Tek aday:** iki farklı bloğu (bir W4 verici, bir W8 alıcı) seç; 992 sıralı
   çift içinden iki tek-müdahale NLL farkının toplamını en küçük yap. Eşitlikte
   küçük verici sonra küçük alıcı. Tahmin pozitifse bile en iyi zorunlu çifti
   raporla; bu durumda otomatik terfi yok. Tüm blokların aşama artışları için
   gerçek hizalı dosya ve H2D maliyetlerinin eşitliğini doğrula. Eski yerel
   hata verisi yalnız betimleyici sıra karşılaştırmasıdır, seçime giremez.
4. Adayı ve kaynak kayıt özetlerini **doğrulama kayıpları okunmadan** sabitle.
   Gerçek birleşik müdahaleyi fit'te ölç (toplamsal tahminin hatası);
   bağımsız 64 pencerede sabit W6, aday ve her iki bloğu +13 döndürülmüş
   eşit-bayt kontrolü tek-politika yolunda ölç. Her üçü tam aynı dosya/H2D
   bütçesinde. Geçiş: fit tahmini <0, doğrulamada aday−W6 ortalama ≤−0,005
   nat/hedef ve tek yönlü %95 üst sınır <0; aday−döndürülmüş üst sınır <0.
   Komşu ikili pencere kümeleri, PCG64 620300, 10.000 tekrar. Geçerse ancak
   *gelecekteki* yeni kör panellere aday olur; geçmezse bu kuralı genişletme.

**Ayrı doğrulama çalıştırılmadan önce kaydedilen SHA-256:** girdi mührü
`620ce6ca811c5e10b82d919f9fa9d2f40f765868f89e58fe69b6f070230e0fc1`;
65 fit koşulu ve dokuz kaynak dosyasına bağlı tek seçim
`7c9866e56c88f5b6e7fe8ccfe227d2797cd7ec16e6925be471f1feff250e464b`.

## Eğitim taraması

Tek başına blok 4'ü W4'e indirmek **−0,001266** nat/hedef (32 pencerenin
21'inde daha düşük kayıp); tek başına blok 1'i W8'e çıkarmak **−0,025663**
(25/32). Böylece seçilen çiftin toplamsal tahmini **−0,026928**.
Blok 1'in ters yöndeki W6→W4 değişimi ise +0,039188: 32 verici arasında
ortalama kaybı en çok artıran blok. Blok numaraları sıfır tabanlı.

Eski, başka eğitim pencerelerinde ölçülmüş yerel hata farklarının blok
sıralaması, buradaki gerçek NLL farklarının sıralamasıyla uyuşmadı
(Spearman W6→W4: −0,135; W6→W8: −0,096; her biri 32 blok). Bunlar
betimleyici değerler; tek başına yerel ölçütün her modelde işlemediğinin
kanıtı değil. Keşifsel olarak 32 fit penceresini ilk ve son 16 diye
ayırınca iki yarıda da aynı alıcı (blok 1), farklı vericiler (2 ve 17)
çıkıyor. Bu kontrol asıl seçimi değiştirmedi.

Dokuz grupta 65 koşul; gruplar toplam 60.061.188.096 dosya baytı okudu,
58.611.990.528 sıkıştırılmış bayt GPU'ya taşıdı. Bu *kalibrasyonun* maliyeti,
bir kullanıcının tek isteğinin maliyeti değildir. Aynı modelin bütün
kopyalarını GPU'ya yüklemedik; bir projeksiyonu ilgili derinlikte açıp o
derinliği isteyen ayrı pencere gruplarına uyguladık. Olağan tek-yerleşim
yoluna karşı en büyük pencere NLL farkları W6 için 6,30×10⁻⁶, W4-blok 0
için 6,67×10⁻⁶, W8-blok 31 için sıfır nat (ön sınır 10⁻⁴).

## Eğitimden ayrılmış doğrulama

Gerçek birleşik fit farkı −0,026899 nat (toplamsal tahminden +0,000029).
Yeni 64 eğitim-doğrulama penceresinde sabit W6 **20,7900**, seçilen çift
**20,2165**, döndürülmüş çift (W4-blok 17, W8-blok 14) **20,8181** PPL.
Aday−W6 ortalama NLL −0,02797, tek yönlü %95 üst sınır −0,01840;
aday−döndürülmüş −0,02932, üst −0,01938. Her iki kıyasta 42/64 pencere
iyileşti. Üç yol da 5.475.663.872 hizalı dosya ve 5.343.543.296 H2D
baytı kullandı. Ön koşul **geçti**; bu hâlâ eğitim korpusundan ayrılmış
bir doğrulama, üretim W4'üne eşdeğerlik sonucu değil.

WSL2 Ubuntu 26.04 ext4 buffered, RTX 4090 GPU 0, 610.88, PyTorch
2.7.1+cu126, TF32 kapalı, bağlam 64, KV yok. Zamanlama/ısınma yok.
Mac ve WSL denetim çıktısı aynı:
`1df3c2f8a4b133377cb40e18fe9e71e80b46bd173ef33ea8d79f4f5dac42c760`.
Küçük kanıtlar `build/anchor-causal-jtPIT7`, tam deney WSL
`$r/anchor-causal.jtPIT7`. `freeze_anchor_blocks.py` → `run_anchor_blocks.py sweep`
→ seçim mühürleme → `run_anchor_blocks.py verify` → `audit_anchor_blocks.py`.
649 taşınabilir test Mac/WSL'de geçti; Mac CPU-native 13 geçti, 20 platform testi atlandı.

## İki kör panelin ön kaydı (sonuçları görülmeden)

Hiçbir seçim değişmeyecek: blok 4 W4, blok 1 W8, diğerleri W6. Sabit W6 ve
+13 döndürülmüş eşit maliyetli kontrol, SHA-bağlı llama.cpp b6000 Q4_K_M.
Önceki deneyin WikiText dışlama listesine eski 64 WikiText penceresini ekle;
Shakespeare'de eski 64 pencereyi dışla. 64 token kenar payı ve 12-token
ortak dizi vetosu iki yeni panel, eski HQRA panelleri ve son fit/gate
arasında uygulanır. 64×64 hedef/panel, PCG64 620306 (WikiText test) ve
620307 (Shakespeare), sonuçtan bağımsız seçim. Bağlamlar ayrı, BOS yok.
Eski GGUF kimlik ve 64-pencere replay kapısı değişmeyecek.
Her panel ayrı: önceki aday−W6 ve aday−döndürülmüş karar eşikleri aynen
korunur, ayrıca aday−Q4_K_M için tek yönlü %95 üst sınır ≤ln(1,01).
Her iki panelde üç koşul da geçmeden adayı sistem deneyine terfi ettirme.
Yalnız yeni pencereler kördür; bunlar yeni birer korpus veya yeni donanım değildir.

Kör panel mührü (çıkarımdan önce):
`68e6826aa11ef7884fb6c193d2b9801c3426f80eb589005b41035cf1c6e1b359`.

## Kör test kararı: iki panelde de kalite koşulları geçti

| Panel (4.096 hedef/panel) | llama.cpp Q4_K_M | Sabit W6 | Blok 4 W4 + blok 1 W8 | +13 döndürülmüş |
|---|---:|---:|---:|---:|
| WikiText-2 test | 19,3467 | 19,7185 | **19,2130** | 19,7370 |
| Tiny Shakespeare | 20,4682 | 20,8264 | **20,0807** | 20,8502 |

Perplexity düşükse daha iyi. Aday−kontrol ortalama NLL (tek yönlü eşlenmiş
%95 üst sınır), nat/hedef:

| Panel | Sabit W6 | Döndürülmüş | Q4_K_M | Q4'ten düşük kayıplı pencere |
|---|---:|---:|---:|---:|
| WikiText-2 | −0,025970 (−0,017630) | −0,026908 (−0,018307) | −0,006933 (−0,000339) | 35/64 |
| Shakespeare | −0,036461 (−0,026789) | −0,037606 (−0,028029) | −0,019114 (−0,011675) | 43/64 |

Eşit paket bütçesinde sabit W6'ya göre PPL kazanımı **%2,56 / %3,58**.
Dış üretim W4'üne göre ortalama PPL **%0,69 / %1,89 daha düşük**.
Seçim testten önce yapıldı; 992 olası çift *eğitim* metninde sıralandı,
kör panellerde yalnız bir aday sınandı. Bu iki kaynak ve 64-token bağlamda
ölçülen dil kalitesidir; tüm görevlerde, daha uzun bağlamda veya başka
modellerde üstünlük göstermez. Önceki olumsuz yerel-hata sonucu da geçerli.

**Aynı bütçe yalnız üç HARP kolu arasında.** Her biri aynı 224 B tablo,
5.475.663.872 hizalı dosya baytı, 5.343.543.296 H2D baytı/panel geçişi.
Q4_K_M GPU'ya tamamen yüklü kalite kontrolüdür. SHA-bağlı GGUF envanterinde
aynı 6.979.321.856 katsayı için 192 Q4_K ve 32 Q6_K matrisi var (ikinciler
16 V ve 16 FFN down); projeksiyon payload toplamı 4.185.391.104 B, tüm dosya
4.368.439.488 B. Bunlar statik format boyutları, Q4'ün ölçülmüş token
başına okuması değil. Daha az bit/bayt, daha az toplam VRAM ya da daha hızlı
decode iddiası yok. Bu seçim eğitimde öğrenilen sabit yerleşimdir; dinamik
token başına politika veya SSD'ye KV yazma değildir.

**Kanıt:** RTX 4090 GPU 0, üstteki yazılım ortamı ve ölçüm ayarları.
Mac ve WSL sonuç SHA-256'sı
`de9edb0e12711b9f45637f42b15b5ed09598aba808f703eefda79792dea65692`.
Kanonik Q4 dosyası ve çalıştırıcı değişmedi. Önceki kontrolün 64 penceresi
en fazla 4,09×10⁻¹⁴ nat farkla eşleşti. Yeni iki panel ve replay'in ham
logitlerinden bağımsız CPU puanlama farkı en fazla 1,20×10⁻¹⁴; altı HARP
geçişinde bağımsız GPU/CPU puanlayıcı farkı en fazla 8,89×10⁻¹⁶ nat.
Son 651 taşınabilir test her iki makinede geçti. WSL ve küçük Mac kopyasında
üstteki kökün `confirmation/` altına bak. Ham GGUF logitleri yalnız WSL'de.

Yeniden yürütme: `freeze_anchor_confirmation.py` → `score_anchor_confirmation.py
external` / `harp` → `audit_anchor_confirmation.py raw` / `result`.
Her komutun `--help` çıktısında girdi yolları tanımlı. GPU tarafında aynı
UUID maskesi ve önceki [GGUF kurulumunu](ANCHOR_ALLOCATION.md) kullan;
Mac yalnız CPU denetimi yapar. WSL tam kök `$r/anchor-causal.jtPIT7`.

**Sıradaki karar: [sistem kapısı](CROSS_FAMILY_DECISION.md).** Aynı
224 baytlık tablo ve HQRA0001 payload ile KV'yi cihazda tutan batch-1
native yürütücüde önce çıktı eşliği, sonra iki gerçek toplam bellek
bütçesinde TTFT, sıcak ortalama/p50/p95 ve SSD/H2D. Küçük WSL ön
kontrolünde geçici kapsamlar 2 ve 4 GiB RAM, sıfır swap değerlerini
gerçekten okudu; bu deneyde çalışan modelin bellek tepesi değildir.
WSL GPU süreç belleği sorgusu `[N/A]`, MPS kontrol programı geçerli PATH'te
yoktu. 2.560 MiB GPU istemci tavanı **henüz kanıtlanmadı**. Kanıtlanamazsa
gecikme karşılaştırması için yerel Linux kullan; kalite sonucunu hız sonucu
ile değiştirme. Klasik Transformer-base ve tam MoE geçişi henüz açılmadı.
