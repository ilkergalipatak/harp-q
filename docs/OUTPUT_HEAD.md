# Çıkış matrisini de SSD'den getirmek: kayıpsızlık kapısı

Mevcut tek-istek Mistral-7B yolunda [girdi satırları](ROW_EMBEDDING.md)
istek üzerine gelebilir. Varsayılan yolda 32.000 × 4.096 çıkış ağırlığı
GPU'dadır (FP32, 500 MiB); aşağıda doğrulanan isteğe bağlı yol bunu kaldırır.
**Girdi ile çıktı aynı sorun değildir.**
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

## Gerçek üretim: üç kaynağın ortak okuma tavanı

`--stream-output-head SEALED_DIR` ile çıkış matrisi GPU'ya bütün olarak
yüklenmez. Linux açılışta yalnız 4096 B üstbilgiyi okur. Her forward için
giriş satırları + projeksiyon paketleri + zorunlu çıkış dilimleri **birlikte**
sığmalıdır. Seçimden sonra 128 sözlük satırından oluşan her 1 MiB dilim
`O_DIRECT` ile okunur, mühürlü SHA-256 ile doğrulanır ve sabit bir pinned RAM
tamponundan GPU'ya aktarılır. Tek BF16 ve tek FP32 ağırlık tamponu toplam
**3 MiB**; hesap FP32, tüm sözlük ve KV GPU'da. Doğrudan okuma, SHA ve kopya
bu sürümde seridir; I/O–hesap örtüşmesi iddiası yoktur.

**Deney:** Kaynak `d95a056`, mevcut onarılmış Mistral-7B; RTX 4090,
Ubuntu 24.04, sürücü 580.178.04, ext4/NVMe. Batch 1; “The sky is”,
4 giriş + 4 yeni token (prefill ve 3 decode; 7 konumda skor).
Swap kapalı ve MPS limiti 2560 MiB (ayırma tanığı 0/2/0).
Her hücre yeni soğuk süreç, tek tekrar, ısınma yok. İki kolda aynı 704 MiB
GPU paket önbelleği; host zarfına göre 256 veya 1280 MiB RAM önbelleği.
Akışlı kolda tavan 4 GiB; yerleşik kontrolde 4 GiB **eksi 250 MiB**.
Kontrole sahte okuma yazılmadı: küçük tavan yalnızca her iki kolda
birebir aynı W6 katmanlarını seçmek, böylece başlık etkisini ayırmak içindi.

| Host tavanı | W6 katmanı (soğuk → sıcak) | Cgroup tepe, yerleşik → akışlı | PyTorch tepe CUDA tahsisi, yerleşik → akışlı |
|---|---:|---:|---:|
| 2 GiB | 3 → 18 | 1590,1 → 1102,9 MiB | 535,1 → 37,9 MiB |
| 4 GiB | 3 → 32 | 2527,6 → 2039,0 MiB | 535,1 → 37,9 MiB |

Her eşte 224.000 sonlu FP32 skor `atol=rtol=0.002` içinde; en büyük mutlak
fark **0,00001717**, 7/7 konumun argmax'ı aynı. Her iki zarfta çıkan ID'ler
`[10931, 28808, 415, 7212]`. Bu referans **aynı kuantize projeksiyonlar +
yerleşik FP32 başlık**; orijinal BF16 checkpoint ile kalite denkliği değildir.
Her iki eşte PyTorch tepe tahsisi 497,16 MiB azaldı; bu sayı native
önbellek, CUDA bağlamı ve MPS dahil tüm cihaz tahsisi değildir.

Bedeli: her forward'da tam 250 MiB ek SSD okuma **ve** H2D. Dört geçişte
her yönde 1000 MiB. Açılıştaki 500 MiB FP32 başlık yükü kalktığından,
bu dört geçişlik süreçlerde toplam disk okuması yaklaşık **500 MiB arttı**.
Eşit 4 GiB tavanlı önceki yerleşik başlık deneyinde soğukta 8 W6 katmanı
sığıyordu; yeni akışlı yerleşimde 3 sığıyor. Önceki deneyin greedy dizisi
de farklıydı: bu nedenle değişiklik varsayılanı değiştirmez. Süreler tek
örnek ve skor gözlemcili; hızlanma, perplexity ya da Pareto sonucu değildir.

Doğrulanmış Ubuntu paketinde tek isteği tekrar etmek için (değişkenler
sırasıyla mevcut Python, pilot kökü [`full/` içerir], derlenmiş projeksiyon
kütüphanesi, satır indeksi ve mühürlü başlık dizinini göstermeli):

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts "$PY" scripts/generate_packed.py \
  --model mistral-repaired --assets "$PILOT_ROOT" --library "$NATIVE_LIB" \
  --embedding-row-index "$ROW_INDEX" --stream-output-head "$HEAD_DIR" \
  --trusted-demand-sha256 5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430 \
  --extent-reads --compact-ram --cache-mib 704 256 --aligned-read-budget-bytes 4294967296 \
  --eligible-prefixes 2 3 --spread-w6-layers --max-new-tokens 4 --prompt 'The sky is' --stream
```

Bu komut ağırlık **okuma tavanını** uygular. Sistem RAM ve MPS limitlerini
de sınamak için alttaki izole panel komutunu kullan.

**Bir baytlık sınır:** Yalnız W4'e izin verilen CLI koşusunda
4.058.071.040 B ile üç kaynak birleşik bütçeye tam sığdı ve ID 272 çıktı.
Üç dosyaya filtreli sistem çağrısı izinde başlığın 4096 B üstbilgisinden
sonra 4 giriş okuması + ardışık 250 × 1 MiB çıkış okuması var. Yerleşik
FP32 çıkış dosyası açılmadı. 4.058.071.039 B ile veri okumaları ve token
yok: yalnız iki doğrudan dosya açılışı + kompakt üstbilgi. Paket baytları
kabul edilen koşunun ayrı native sayacından (3.795.845.120 B) gelir.

Tekrar: `bash scripts/stream_head_pilot.sh PYTHON ROW_INDEX SEALED_DIR NEW_PANEL`;
eşik için `bash scripts/stream_head_boundary.sh PYTHON FULL_PACKAGE LIB ROW_INDEX SEALED_DIR NEW_TRACE`.
Ubuntu kanıtı: `harpq-stream-head.ZCt1D2/{panel,trace}`. Panel raporu SHA-256
`bc1969186305b262e1b99c578e466e3555b23beb51e5e3ed18f34f98a03708a5`.
Bağımsız eşik iz denetiminin SHA-256'sı
`810d9aeaa9a10bad33a43bbe28fce2ac68897fa7d33912c53ad439aff3296509`.

**İkinci kapı, ölçüm öncesi:** başlığın serbest bıraktığı alanın 448 MiB'ını
GPU paket önbelleğine ver (704 → 1152 MiB). İki yeni soğuk süreç; önceki
panellerden SHA ile bağlı yerleşik-704 ve akışlı-704 kollarının ikisi de bu
kez **tam 4 GiB** gerçek tavan kullanır. Aynı istem, MPS, RAM ve swap sınırları.
Ek hassasiyetin dil kalitesini yükselttiğini varsaymadan, her geçişin
W6 katman sayısını, gerçek hizalı okuma ve H2D ağırlık trafiğini raporla.
Eşit hassasiyet geçmişinde skorlar birebir aynı olmalı; her yeni kol ayrıca
KV ve native projeksiyon kullanmayan yoğun replay ile sınanmalı. İyileşme
çıkmazsa da olduğu gibi raporlanır; eski koşularla zaman karşılaştırılmaz.

## 448 MiB'ı ağırlık önbelleğine geri verme

Eşit **gerçek** 4 GiB/forward tavanında sonuç aşağıda. Baytlar üç sıcak
decode geçişinin ortalaması, MiB; SSD = giriş satırları + paketler + varsa
başlığın hizalı okuması. H2D = aynı üç kaynaktan GPU'ya giden ağırlık,
aktivasyon veya KV değil. 2 ve 4 GiB koşullarında sırasıyla 256 ve 1280
MiB RAM paket önbelleği kullanıldı.

| RAM | Başlık / GPU paket önbelleği | W6 katmanı: ilk → sonraki | SSD MiB/geçiş | H2D MiB/geçiş |
|---|---|---:|---:|---:|
| 2 GiB | Yerleşik / 704 MiB | 8 → 23 | 4072,64 | 4229,32 |
| 2 GiB | Akışlı / 704 MiB | 3 → 18 | 4039,82 | 4203,04 |
| 2 GiB | Akışlı / 1152 MiB | 3 → 23 | 4077,64 | 4241,29 |
| 4 GiB | Yerleşik / 704 MiB | 8 → 32 | 3620,02 | 4726,64 |
| 4 GiB | Akışlı / 704 MiB | 3 → 32 | 3870,02 | 4976,64 |
| 4 GiB | Akışlı / 1152 MiB | 3 → 32 | 3870,02 | 4738,60 |

2 GiB'de geri verilen alan sıcak geçişin beş W6 katmanını geri kazandırdı;
aynı anda **daha az trafik** sağlamadı, çünkü planlayıcı boşalan bütçeyi
ek hassasiyete harcadı. 4 GiB'de iki akışlı kolda da tüm katmanlar W6:
çıktı skorları birebir aynıyken aynı SSD trafiğiyle H2D **238,03 MiB/geçiş**
azaldı. Her iki zarfta da, yerleşik başlık kontrolüne göre ilk geçişte beş
W6 katmanı daha az ve sıcak H2D hâlâ 11,97 MiB daha yüksek. Dolayısıyla
akışlı çıkış başlığı, VRAM kısıtında bir yerleşim seçeneği; koşulsuz hız,
trafik veya kalite üstünlüğü değil.

**Bağımsız hesap da geçti:** 1152 MiB GPU paket cache'iyle her iki zarfta
dört greedy ID `[10931, 28808, 415, 7212]`. Ayrı süreç, aynı kuantize
ağırlıkları matris matris açtı; GPU KV geçmişi veya native paket kernelini
kullanmadan 224 projeksiyonla tek nedensel geçiş yaptı. 7 × 32.000
FP32 skorun her biri tolerans içinde, her konumun argmax'ı aynı. En büyük
mutlak fark 2 GiB için **1,72×10⁻⁵**, 4 GiB için **1,53×10⁻⁵**.
Kaynak `ecc39cc`, Mac ve Ubuntu'da 488 Python testi geçti.
`harpq-stream-head.ZCt1D2/reinvest-ecc39cc/panel`: trafik `audit.json`
SHA-256 `b9034b1786b8a775d7662de4e8c8f76f4a6489c0bc55832cc9838d54a831491a`,
bağımsız `dense.json` SHA-256 `2dc168999b22eaccb0bc167c12fe8c2bfefd7e3f2eecd4d3ba4c482402447e15`.
