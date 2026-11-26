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
