# Mistral-7B: ağır sıralama sapmaları başka metinlerde var mı?

**Ölçümden önce:** [tek ortak geçmişteki tanıdan](MISTRAL_SPIKE.md) sonra
belirlenen ikincil analiz. Kaynak, daha önce PPL için puanlanmış
[64 sabit WikiText-2 test penceresi](UPPER_HOLDOUT.md); yeni, görülmemiş
bir doğrulama paneli değildir. Her pencere 65 ID, 64 nedensel hedef.
İstem eleme, metin üretme veya yeni kalibrasyon yok.

Her hedefte aynı gerçek geçmişe verilen 32.000 skoru karşılaştır. Bir
kolun argmax'ı için özgün modelde sıra = 1 + **kesinlikle daha yüksek**
skorlu ID sayısı; argmax eşitliğinde küçük ID seçilir. Eşik **sıra ≥1.000**;
ayrıca ≥10.000, kaç ayrı pencere, seçilen ID'nin gerçek hedef olduğu
istisnalar, top-1 uyumu ve önceden adı konmuş ID 21984 sayıları raporlanır.
Özgün modeli taklit etmemek, tek başına dilbilgisi hatası anlamına gelmez.

Sabit W4/W6/W8, ilk sekiz konum W4 sonrası W6 olan eski karma plan,
llama.cpp Q4_K_M ve Q6_K: altı kol **aynı 4.096 hedefte**. Karma kol
yeni üreticinin katman bazlı çizelgesi değildir. Birden çok kolda aynı
pencereler kullanılır, bağımsız dil örneği diye toplanmaz. Her ham skor
dosyası önce kabul edilmiş raporuna SHA-256 ile bağlıdır. Tam sıraları
saklamak yerine eşik vakaları (konum, seçim, sıra, gerçek hedef, özgün
argmax) saklanır. Skorlar önceden RTX 4090'da üretilmiştir; bu yeni
sayım Ubuntu CPU'dadır ve hız iddiası değildir.

Çalışan karma kolda aynı aykırı token en az iki ayrı pencerede ≥1.000
sırasıyla seçilirse MLP alt ailelerini denemek için gerekçe vardır.
Gözlem kodu ve eşikler açılmadan önce sabittir; bu pencereler bir
müdahale seçmek **ve** o müdahaleyi doğrulamak için kullanılamaz.

```sh
PYTHONPATH=src:scripts "$PY" scripts/mistral_tail.py "$UPPER_STUDY" "$NEW_REPORT"
```

## Ubuntu sayımı

| Temsil | Özgün top-1 ile aynı | Özgünde sıra ≥1.000 (pencere) | Sıra ≥10.000 | GroupLayout seçimi |
|---|---:|---:|---:|---:|
| W4 | 3.096 | 59 (50) | 20 | 4 |
| W6 | 3.526 | 53 (40) | 26 | 16 |
| W8 | 3.792 | 22 (14) | 10 | 0 |
| İlk 8 W4, sonrası W6 | 3.371 | 67 (49) | 31 | 16 |
| Q4_K_M | 3.838 | 1 (1) | 0 | 0 |
| Q6_K | 3.962 | 0 (0) | 0 | 0 |

Her satırın paydası 4.096. Eşik vakalarının hiçbirinde seçilen ID gerçek
hedef değildi. Özgün model de hiçbir konumda 21984 seçmedi. Karma koldaki
16 seçim farklı pencerelerde; hepsi özgünde ≥1.000 ve **hepsi yeni
satır (13) girdisinden sonra**. İlgili 4.096 girdinin 114'ü yeni satırdı.
Son ayrıntı keşifsel; her yeni satırda hata olduğuna işaret etmez.
Ubuntu `harpq-mistral-tail.gIkjfU/tail.json`, kaynak `b677dfa`, SHA-256
`8186787dc5214da2e1ddb92a0da1c871a93ada9b4c3f635befc84b3b690bc786`.

### MLP alt aileleri: müdahale protokolü

Aynı geçmişi tut: önce veritabanı örneği, sonra pencere/konum sırasında
ilk ayrı korpus vakası (sıfır tabanlı 1/39). İkisinde de 40 ID vardır.
Sabit attention kuantize iken sekiz lane: bit maskesinde 1=gate, 2=up,
4=down; bit açıksa kayıtlı tarihsel prefix, kapalıysa özgün BF16 ağırlık
FP32 hesapta. Dokuzuncu lane bütünüyle özgün modeldir. Kontroller:
iki örnekte de özgün ve tam kuantize; veritabanında ayrıca attention
kuantize / MLP özgün. Her kontrolde 40×32.000 skorda `atol=rtol=.002`
ve her konumda aynı argmax gerekir. Karşılaştırma gerçek hedef öncesinde
biter. Örnekler hata olduğu için seçildi; bir tedavinin genel testi değil.

İki ek, yalnız paket prefix'leri kullanan aday: W6 kabul edilmiş
katman/konumda gate/up hassasiyetini W8/W4 veya W4/W8 yap; W4 konumunu
ve down matrisini değiştirme. Gate ve up'ın 3. ve 4. aşamalarındaki
paket boyu listeleri 32 katmanın her birinde aynı değilse dur. Bu eşitlik
**paketlerin soğuk ayak izidir**; canlı cache isabeti veya gerçek SSD/H2D
baytı eşitliği değildir. Üretim çizelgesi değişmez. İki vakayı düzeltse
bile, kalibrasyon ve ayrılmış kontrolde genel kalite ve gerçek
SSD→RAM→GPU ölçümü olmadan aday varsayılan yapılamaz.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OPENBLAS_NUM_THREADS=1 "$PY" scripts/mistral_mlp_factor.py \
  "$SPIKE_STUDY" "$TAIL_REPORT" "$UPPER_STUDY" "$PACKET_STUDY" "$ORIGINAL_PILOT" "$NEW_OUTPUT"
```
