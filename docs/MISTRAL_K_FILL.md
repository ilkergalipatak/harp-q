# Mistral: eksik iki bit için aktivasyondan öğrenilen düzeltme

## Ölçümden önce: yalnız geliştirme taraması

[Sabit 16 atlama](MISTRAL_K_TAIL_SELECTION.md) politikası değişmez:
0535bf9e260a5f89f00ea80b2002e19ccbbd7670274d86cc3b576faa7c3f84a6.
Alternatif sadece bu 16 Q6_K projeksiyonun iki paketlik öneğinde çalışır.
Tam üçüncü paket ve Q4_K dosyalarının anlamı değişmez. Dört karşılaştırma:
tam önek, 2 dolgusu, ek veri taşımayan 1,5 dolgusu ve satır başına
öğrenilmiş 2+β dolgusu. Temsil kesirli FP32 ağırlık üretir; tam
katsayıyı bit düzeyinde kurtardığı iddia edilmiyor.

WikiText **train** içinden yeni 32×64 fit ve 64×64 tarama hedefi;
tohumlar 620321/620322. Daha önceki dört panel ailesi ve eğitim ızgarası
dışlanır; aynı kaynakta 64 token boşluk, paneller arası ortak 12-gram yok.
Fit yalnız ilk diziyi görür. Tüm omurgayı orijinal 2 dolgulu politika
ile yürütür; bu aktivasyonlarda her seçili projeksiyon için R=X(Wtam−W2)ᵀ,
S=X(W3dolgu−W2)ᵀ. Buradaki 3 de yalnız eksik kodun doldurma değeridir,
tam üç paketli önek değildir. Çıktı satırı başına β=Σ(SR)/Σ(S²),
[−2,+1] içine kırp, sıfır enerjide 0, bir kez FP16'ya yuvarla.
Sabit 1,5 kontrolde β=−0,5. Dosyalama, hizalama ve aktarım hesaba katılır.

GPU 0, kaynaklar gizli, ölçümde eksik 16 son dosya fiziksel olarak
bağlanmaz. Sıra sabit, FP32, TF32 ve KV kapalı; tüm 224 projeksiyon.
Sadece eğitimden ayrılmış tarama metni; resmi dil/hız kabulü değil.
Her kolda aynı 64 pencere, 32 komşu pencere çifti, PCG64 620300 ile
10.000 eşlenik bootstrap, tek yönlü %95 üst NLL sınırı. Bir düzeltme
adayının tam öneğe karşı üst sınırı ≤ ln(1,01), 2 dolgusuna karşı
üst sınırı <0 ve hizalı düzeltmeler dahil dosya/H2D tasarrufu >0 olmalı.
Her iki aday bunları geçerse ek paket sadece öğrenilmiş eksi sabit 1,5
üst sınırı <0 ise haklı görülür; aksi halde masrafsız 1,5 tercih edilir.
Hiçbiri geçmezse ikisini de durdur. Yeni kapalı WikiText test ve
Shakespeare ancak bu taramayı geçen tek dondurulmuş aday için; eski
panellerle yeni seçim, eşik değişikliği veya yayın performans iddiası yok.
