# Çıkış matrisini de SSD'den getirmek: kayıpsızlık kapısı

Mevcut tek-istek Mistral-7B yolunda [girdi satırları](ROW_EMBEDDING.md)
istek üzerine gelebilir; 32.000 × 4.096 çıkış ağırlığı hâlâ sürekli
GPU'dadır (FP32, 500 MiB). **Girdi ile çıktı aynı sorun değildir.**
Greedy seçimde bir sonraki ID bilinmediğinden tam ve kesin skor için
tüm sözlük satırlarını hesaba katmak gerekir. Hedef, bunları aynı anda
tutmak yerine sırayla okumaktır; daha az sınıfın skorunu hesaplamak değil.

İlk kapı, onarılmış paketin makbuzundaki tek tensörlü FP32 dosyanın
SHA-256'sını doğrulayarak 128 satırlık dilimler halinde incelemektir.
BF16 ve IEEE FP16 ayrı ayrı denenir; her aday geri açıldığında bütün
131.072.000 FP32 bit deseninin (işaretli sıfır dahil) **aynen** geri
dönmesi gerekir. Sonlu olmayan ağırlık reddedilir. İki biçim de uyarsa
BF16 seçilir; ikisi de uymazsa raporda kayıpsız biçim yoktur. Araç
kayıplı bir alternatif seçmez. Doğrulama projeksiyon paketlerini okumaz,
model çalıştırmaz ve yeni model indirmez.

```sh
PYTHONPATH=src "$PY" -m harpq.output_head "$FULL_PACKAGE" "$NEW_REPORT"
```

İsteğe bağlı `--compact-file "$NEW_HEAD"` ayrı ve yeni bir safetensors
dosyası yazar. Tek tensörün veri başlangıcı 4.096 bayttır. Her 128 satır
için 1 MiB'lık veri, bağımsız dilim SHA-256'sıyla eşleşmelidir. Dışa
aktarıcı kaynak dosyayı ikinci defa doğrular ve bütün kontroller bitene
kadar hedef dosyayı yayımlamaz. Mevcut dosyayı değiştirmez; eski modelin
makbuzu, ağırlıkları veya varsayılan çalışma biçimi değişmez.

İkinci süreçte `PYTHONPATH=src "$PY" scripts/check_output_head.py "$FULL_PACKAGE"
"$NEW_REPORT" "$NEW_HEAD" "$NEW_PROOF"` her iki dosyayı kurulu safetensors
okuyucusuyla açar. Tüm dilimlerde PyTorch FP32 bit desenlerini ve kompakt
bayt SHA'larını bağımsız karşılaştırır. Bu kontrol de yalnız CPU'da çalışır.

**Neden doğrudan FP32 okumuyoruz?** [Gerçek soğuk W4 kaydında](JOINT_ROW_BUDGET.md)
“The sky is” için projeksiyonlar + dört giriş satırı 3.795.927.040 B.
500 MiB başlık da her geçişte okunursa toplam **4.320.215.040 B**;
4 GiB tavanı 25.247.744 B aşılır. Tam kayıpsız 16 bit mümkünse
hizalı başlık payload'ı 250 × 1 MiB olur. Aynı geçiş 4.058.071.040 B
tutar; aşama maliyeti 59.310.080 B olan üç tam katman yükseltmesine
yer kalır, dördüncü sığmaz. Dosya üstbilgisi açılışa aittir.
Bu bir bütçe hesabıdır; gerçek başlık okuması, hızlanma veya kalite sonucu değildir.

Sonraki deneyde başlık için de okumadan önce rezervasyon, dilim başına
doğrulama ve sınırlı GPU çalışma tamponu gerekecek. GPU'da tutulan
başlık kontrolüyle tam sözlükte FP32 skorlar, greedy ID'ler, tepe bellek,
SSD ve H2D baytları karşılaştırılmadan varsayılan yol değişmez.

## Ubuntu: gerçek ağırlıkta kayıpsızlık doğrulandı

Onarılmış Mistral-7B paketi, kaynak `7989b39`, Ubuntu 24.04. Birinci
süreçte 131.072.000 sonlu FP32 değerin BF16 gidiş-dönüşünde **0** bit
deseni değişti; standart FP16'da **131.459** değer değişti. Bu nedenle
BF16 kullanıldı. Veri alanı **262.144.000 B** (250 MiB), ayrıca 4.096 B
standart üstbilgi. İkinci süreç, dosyaları safetensors/PyTorch ile
yeniden açıp 250 dilimin her birinde özgün FP32 ile bit bit eşitliği
doğruladı. Bu ölçümde model çalıştırılmadı. Yeni dosya hazır olsa da
standart üretici halen 500 MiB FP32 başlığı GPU'da tutar.

Ubuntu: `harpq-row-clock.psnrkq/head-exact-7989b39`.
Standart dosya `head.safetensors` SHA-256
`d3db58530cd8fd4c654845f2629747247e5a7f12202a12b0020be966725e2d97`;
dilim özetleri dahil `probe.json` SHA-256
`57813f1d0bc9b23eaee063caf94ddbe0cea3f738e16779ac521a82e9630fc192`;
bağımsız `proof.json` SHA-256
`08c6b46b63938d52ca7517344b1cd280d9dc657ebd40a2805954335699802827`.
479 Ubuntu Python testi geçti. Ağırlık yalnız o makinedeki özel deney
dizininde; Git'e veya Mac'e taşınmadı.
