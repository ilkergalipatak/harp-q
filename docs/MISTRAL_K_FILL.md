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

## Sonuç: tek sayılık düzeltmeyi ilerletme

Fiziksel RTX 4090 GPU 0'da ek indirme olmadan tamamlandı. Tablo fit verisi
değil: her kolda aynı **64 yeni eğitim penceresinin 4.096 ayrı hedefi**.
PPL düşükken daha iyi. Üst sınır göreli PPL ölçeğinde, önceden belirtilen
eşlenik tek yönlü %95 sınırının üstel dönüşümü.

| Yol | PPL | Tam paketlere göre fark / üst sınır | Eski 2 dolgusuna göre fark / üst sınır |
|---|---:|---:|---:|
| Tam önek | 16,37447 | — | — |
| Eski sabit 2 | 16,42042 | +%0,281 / +%0,869 | — |
| Sabit 1,5 | 16,41927 | +%0,274 / +%0,739 | −%0,007 / +%0,203 |
| Öğrenilmiş satır değeri | 16,38105 | +%0,040 / +%0,386 | −%0,240 / **+%0,090** |

Öğrenilmiş eksi 1,5: −%0,233, üst sınır +%0,005.
Öğrenilmiş kol eski dolguyu 35/64 pencerede geçti; **ikisi de** eski
dolguya karşı üst sınırı sıfırın altına indiremedi. Tam öneğe karşı %1
toleransı bu *tek tarama metninde* her iki aday için de geçmek, eksik
olan üstünlük koşulunu telafi etmez. Ön kaydın sonucu `choice=null`.
Yeni WikiText test/Shakespeare pencereleri açılmadı, llama.cpp ile yeni
karşılaştırma veya hız ölçümü yapılmadı. Eski test verileri yeniden ayarlanmadı.

16 projeksiyon × satır başına FP16: 40.960 katsayıdan yalnız 153 tanesi
kırpıldı; sıfır enerjili satır yok. Her gerçek ileri geçişte tam önek
4.187.357.184 hizalı projeksiyon dosya baytı / 4.185.391.104 H2D gövde
baytı kullandı. Eski dolgu ile sabit 1,5: 4.061.462.528 / 4.059.561.984 B.
Öğrenilmiş: **4.061.626.368 / 4.059.643.904 B**; bunun 163.840 / 81.920 B
kısmı gerçekten okunan / GPU'ya taşınan düzeltme. Öğrenilmiş worker ayrıca
başlangıçta **15.541 B** politika-fit doğrulama kaydını yalnız CPU'ya
okudu. Onu da ilk geçişe yükleyince tam öneğe göre net dosya tasarrufu
125.715.275 B; H2D gövde tasarrufu 125.747.200 B. Ortak normlar, embedding
ve başlık değişmedi. Bu mantıksal sayılar fiziksel NAND, zaman veya VRAM değil.

### Daha çok kalibrasyon mu, başka bir temsil mi?

Karar alındıktan sonra, **aynı tarama girdilerinde** her seçili matriste
eksik paketin gerçek çıktı hatasını ayrıca ölçtük. Bu kez tam paket
yalnız karşılaştırma için görünürdü; ağın devamına yine eski 2-dolgulu
çıktı verildi. 4.096 hedef kaybı başlangıç koluyla bayt bayt eşleşti.
Her satırda aynı girdilerin gerçek hatasını *sonradan* en aza indiren
sınırsız, yuvarlanmamış tek sayının kuramsal tavanını da hesapladık.
Bu sayı kaydedilip yeni politika olarak kullanılmadı.

| Gerçek çıktı karesel hatasının giderilen yüzdesi; rol başına 8 projeksiyonun medyanı | Sabit 1,5 | Eğitimde öğrenilen | Aynı girdide en iyi tek sayı |
|---|---:|---:|---:|
| Attention V | %20,19 | %23,96 | %24,20 |
| FFN down | %20,47 | %21,54 | %21,70 |

Her iki düzeltmede gerçek yeniden oluşturulan matrislerle ölçülen oranlar
ile satır istatistiklerinden hesaplanan oranlar en fazla 8,3e−9 mutlak
fark gösterdi. Öğrenilmiş oran ile aynı girdi tavanı arasındaki fark
16 projeksiyonun **hiçbirinde 0,76 yüzde puanı aşmadı**. Bazı matrisler
farklı: blok 0 attention V'de öğrenilmiş değer hatanın %67,72'sini
gideriyor. Bunlar matris çıkışı hata enerjisi, PPL yüzdesi değil.
Bu veride aynı satır-parametresini daha uzun eğitmenin getirisi
sınırlı. Sonraki araştırma sorusu: kalan hatanın **girdiye bağlı ortak
bir yönü** küçük bir ek paketle tahmin edilebiliyor mu? Önce yeni
eğitim girdilerinde sabit tek yönün açıklayabildiği hatayı ve tüm
baytlarını ölç; bağımsız düzelme yoksa tam model taramasına ilerleme.

### Yeniden denetim

WSL `$r/kfill.lJ4jcW`, yerel küçük kanıtlar `build/kfill-lJ4jcW`.
Kaynakta ön kayıt `fb234fb`, izole ölçüm `505b455`. Puanlayan kısa
kollar 16 eksik dosyanın hiçbirine erişemedi; `probe` bunlardan ayrı
süreçtir. Fit ve tarama panel mührü:
`3cd40cabbd176dd6ef6967fef7beff3d08145ccdba2179a37ad6744d800016dd`.
Mac ve WSL karar dosyaları aynı SHA-256:
`1b2adc7b34359c8a0f8e91cfa5f65fb80bcea99233ede20e343883ca3eabbf59`.
Teşhis raporları da aynı:
`229ed49d8ed6f043c77b6d1219c02b4e6a000327480a5b8b483be9442385e4ff`.
WSL: gerçek CUDA kitaplığı dahil 701/701 Python testi geçti.
Mac: 698 Python testi geçti, 3 platform atlaması; native 13 geçti ve
20 platform atlaması. Mac'te NVIDIA zamanlaması yapılmadı.

```sh
export PYTHONPATH=src
python scripts/audit_k_fill.py build/kfill-lJ4jcW \
  build/ktail-q0eNje/out/fit/policy.json build/kanchor-Zb7skB/packs/manifest.json \
  build/anchor-allocate-LRK8uR/panels build/anchor-causal-jtPIT7/panels \
  build/anchor-causal-jtPIT7/confirmation/panels build/ktail-q0eNje/panels
python scripts/audit_k_fill_probe.py build/kfill-lJ4jcW build/kanchor-Zb7skB/packs/manifest.json
```
