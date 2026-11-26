# Mistral-7B: sabit bayt dağılımının ayrılmış testi

**Çıktılar açılmadan kayıt:** [train taramasını](MISTRAL_MLP_BUDGET.md)
geçen tek aday, ilk 8 pozisyon W4 ve sonra MLP gate/up/down W4/W6/W8,
attention W6. Karşılaştırma ilk 8 W4 sonra her yerde W6. Başka aday,
token maskesi, ayarlanabilir eşik veya yeni ağırlık yok. Orijinal BF16
ağırlık/FP32 hesap ve llama.cpp Q4_K_M aynı etiketlerde betimleyici kalite
kontrolleri: bunlar bellek veya gecikmesi eşlenmiş kollar değildir.

32 train penceresi veya iki seçilmiş hata kullanılmaz. WikiText-2 **test**
token akışını 64 eşit parçaya böl. Her parçada merkeze en yakın temiz
65-ID pencereyi seç; eşit uzaklıkta küçük başlangıç. Önceki 128 dışlama,
128 W4, 64 üst-prefix ve 6 kör metin aralığından ve yeni pencerelerden
en az 64 kullanılmayan ID ayır. Tam 65 ID testte yalnız bir yerde bulunmalı,
train veya validation akışında hiç bulunmamalı. Uygun pencere yoksa dur.
Bu araştırma içi çakışma kontrolüdür, ön eğitimden dışlama kanıtı değildir.
Koordinatları, ham veri/tokenizer sürümünü ve ID dizilerinin özetlerini
ilk model skorundan önce kaydet; skor dosyalarına göre yeniden örnekleme yok.

Tüm 64×64=4.096 gerçek hedef, 32.000 kelimelik sözlük. İki HARP kolu
ilk 512 konumda `rtol=atol=.002` içinde ve aynı top-1'i vermeli.
Birincil aday−standart ortalama dil kaybı farkı **≤−0,01 nat/hedef**,
metin sırasında komşu pencere çiftleri üzerinden %95 bootstrap üst sınırı
**<0** (32 küme, 10.000, seed 20261126) olmalı. Ağırlıklandırma eşit
pencere/konum. Özgün modelde sıra ≥1.000 olan seçimler **kesin azalmalı**,
21984 dışındakiler artmamalı. Dört koşulun hepsi gerekli. Özgün top-1 uyumu,
PPL ve her kolun sıra sapmaları ayrıca raporlanır. Başarısızlıkta bu
filtrelemeyi yeniden ayarlama veya tanısal `up` ile değiştirme yok.

Geçerse, aynı soğuk aşama bütçesinin **gerçek** SSD→RAM→GPU yolunda iki
bellek tavanında nasıl harcandığı ayrı kapı: GPU KV, tam logit eşliği,
isteğe göre paketler, SSD/H2D baytları ve gecikme. Buradaki yoğun hesap
bu sonucu sağlamaz. Varsayılan çizelge değişmez.

Ubuntu `harpq-mlp-confirm.X9PiWh`: girdi protokolü
`695f24cec5dfe914646f973e2b51948258c48762d2e360e0fb29e9a1c4a5f32c`,
girdiyi donduran kaynak `ebb6379`. Ölçümü yeni, boş bir hedefte tekrarlamak için:

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 "$PY" scripts/score_mlp_holdout.py \
  "$STUDY/inputs" "$ORIGINAL_MISTRAL_PILOT" "$PACKET_KERNEL_ROOT/study" \
  "$GGML_SCORE_CONTROL" "$Q4_K_M_GGUF" "$NEW_OUTPUT"
```
