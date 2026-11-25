# Mistral-7B: saklı örneklemde temsil kalitesi

25 Kasım 2026. Bu deney `MISTRAL_BASE_RESIDENCY.md` içindeki trafik/gecikme
deneyinden ayrıdır. Soru: mevcut 128×128, group128 paketlerin 4-bit ve 6-bit
prefix'leri, aynı modelin özgün ağırlıklarına göre sonraki-token kaybını ne kadar
değiştiriyor? Karşılaştırma **aynı FP32 hesap** ile yapılır. Özgün depolama
hassasiyetindeki ağırlıklar projeksiyon başına FP32'ye çevrilir; bu, BF16
GPU aritmetiğiyle ölçülmüş bir baseline değildir. Native JIT hız veya bellek
sayıları bu kalite yolundan çıkarılmaz.

Ölçüm öncesi sabitlenen kapsam:

- WikiText-2 raw validation, revision `b08601e04326c79dfdd32d625aee71d232d685c3`,
  yerel parquet SHA-256 `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`.
  Tüm satırlar boş satırlar dahil iki LF ile birleştirilir. Mistral'ın sabit yerel
  tokenizer'ı, BOS/EOS eklemeden ve kesmeden 292.994 ID üretir.
- Sekiz pencere başlangıcı `floor(i*(N-129)/7)`: 0, 41.837, 83.675, 125.513,
  167.351, 209.189, 251.027, 292.865. Pencere 129 ID, giriş ilk 128,
  hedef sonraki 128. Dondurulmuş `ids.npy` SHA-256:
  `93d83e8011f2220de2562489adf81ab507bde3446bbbd2b720045768b5d1a677`.
  Pencereler arası KV/bağlam taşınmaz. Bu 1.024 hedef **tam WikiText PPL değildir**.
- Aynı model makbuzu, 224 projeksiyon, aynı 67 ortak FP32 parametre. Her koşul
  ayrı süreçte. 8×128 tek teacher-forced batch; FP32, TF32 kapalı, eager attention,
  deterministik; KV cache kapalı. Offline oracle tek bir 224 MiB projection tamponu
  kullanır. Özgün checkpoint tekrar kuantize edilmez; W4/W6 yalnız doğrulanmış
  stage'lerden NumPy ile açılır. Kalibrasyon, fine-tune, test split veya yeni indirme yok.
- Bağımsız denetim: 8×128×32.000 FP32 logit saklanır; NumPy FP64 log-sum-exp
  ile **her hedefin** kaybı yeniden hesaplanır ve CUDA cross-entropy ile
  `atol=rtol=2e-5` sınırında eşleşmelidir. PPL, tüm hedeflerin ortalama NLL'inin
  üstelidir. Orijinale göre PPL farkı, doğru top-1 ve top-1 uyumu ayrı raporlanır.
  Eşik sonradan seçilmez; negatif kalite sonucu da raporlanır. GPTQ/RTN,
  benchmark üstünlüğü, uzun bağlam ve bağımsız test başarısı bu deneyin dışında.

**Yoğun kalite yolu ile native yürütme arasındaki bağ.** Yoğun sonuçlar
elde edildikten sonra, ancak native kontrolün sayıları görülmeden seçilen sabit
altküme: ilk ve son pencerede ilk dört hedef. W4 ve W6 için, 256/256 MiB
seçici session üzerinde her pencerenin KV'sini yeniden başlat, aynı ID'leri
sırayla ver. Her konumda 224 projeksiyon ve tüm istenen aşamalar çalışmalı;
32.000 logitin tamamı `atol=rtol=0.002` içinde, argmax aynı olmalı. Yalnız
bu sekiz konum/prefix native'de denetlenir; 1.024 hedefin tümünün SSD'den
tek tek geçirilmiş olduğu anlamına gelmez.

Bu native kontrol **iki prefix'te de geçti**: sekizer argmax aynı, 256.000'er
logitte en büyük mutlak fark W4 için 6,4373e-5, W6 için 7,2479e-5.
Sonuç dosyası SHA-256 `912fc4725cb22003266abe1a8671fcbf67f3ed5d15edc25e6698f3e9d4e64fe9`;
iki ham logits dizisinden ayrıca yeniden denetlendi. Kaynak `d54d942`.

## Ölçüm ve sınırları

**Sonuç.** Küçük sabit örneklemde bu Mistral temsilinin W4 kaybı çok büyük;
W6 orijinale belirgin şekilde daha yakın, fakat eşdeğer değil. Tüm hedeflerdeki
NLL'nin ayrı CPU/FP64 hesabı CUDA kayıplarını doğruladı. İki denetim aynı
JSON'u verdi (`39984ac9995ac93e653034bec7b1b7df503d731bf236118d861c0d481ca0e20c`).

| Temsil | Ortalama NLL | PPL ↓ | Doğru top-1 / 1.024 | Özgün top-1 ile eşleşme / 1.024 |
|---|---:|---:|---:|---:|
| Özgün BF16 ağırlık, FP32 hesap | 2,3850 | 10,8590 | 538 | 1.024 |
| W4, base + 1 residual | 6,6606 | 780,9948 | 224 | 372 |
| W6, base + 2 residual | 2,5182 | 12,4062 | 518 | 884 |

W4 PPL orijinalin **71,92 katı**; W6 **%14,25** yüksek. W4'te sekiz pencerenin
dördünde ortalama NLL 9,90'ın üzerinde, diğer dördünde 1,77–4,07. Sadece
`The sky is` devamını doğru üretmek bu farkı yakalamaz. Bu paketler group128
kalibrasyonsuz Mistral dönüşümünden gelir; bu sayılardan TinyLlama'nın kalibre
temsilinin veya başka bir W4 yönteminin aynı kaybı gördüğü çıkarılamaz.

Olumsuz sonuçtan sonra yapılan **kaynak→paket tanı kontrolü** (bir kalite
ölçümü değil): sabit shard'lar tekrar hash'lendi. Her matrisin orta ve son
128×128 tile'ı doğrudan özgün değerlerden NumPy ile yeniden üretildi. Birleşik
paketten okunan 448 tile × dört stage = **1.792** karşılaştırmada tüm kodlar
ve FP16 ölçek bitleri eşleşti. Tüm ağırlıkların yeniden kodlandığı veya hatanın
tek sebebinin belirlendiği iddia edilmiyor. Sonraki araştırma: ayrı eğitim /
kalibrasyon metninde ilk bozulan blokları ölç, W4/W6 seçimini ve bütçesini orada
sabitle; bu sekiz pencereyi ayar seçmek için yeniden kullanma. Son testi
daha geniş, dokunulmamış örneklemde yap. Bu takip deneyi ayrı eğitim ve test dosyalarıyla
[tamamlandı; iki karma bütçeden yalnız biri önceden belirlenen ölçütü geçti](MISTRAL_MIXED_PREFIX.md).

## Kanıt dizini ve komutlar

Ubuntu kökü: `/home/ilkergalipatak/harpq-mistral-quality.15MQVA`. Kaynak
`42d8dd3`; kaydedilmiş protokolün SHA-256'sı
`ed10758d695f884c17bae497be13467bb80dd5c23be3f2292b7dd2e485837616`.
Tile denetimi için ek kaynak `938460f`, ham özet `tile-check.json` SHA-256
`d8e635b9efc69b9693b05d4149df622c8cf4b7153473d61b06d7b2360bf8047b`.
Mac ve Ubuntu'da 256/256 Python testi, smoke ve iki golden geçti.
Yeni bir deneyde yeni bir çıktı dizini kullan. Aşağıdaki komutlar yalnız mevcut
yerel model/veri ve Mistral için derlenmiş CUDA kitaplığıyla çalışır:

```sh
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
pilot=/home/ilkergalipatak/harpq-mistral.1EkKjY
assets=/home/ilkergalipatak/harpq-model-pilot.XXprIs
py="$assets/venv/bin/python"
lib=/home/ilkergalipatak/harpq-residency.nHKSPK/src/build/cuda/native/cuda/libharpq_torch_projection.so
out=/path/to/new/quality-root
"$py" scripts/run_mistral_quality.py freeze --pilot "$pilot" --data "$assets/assets/data/wikitext-2-raw-v1/validation-00000-of-00001.parquet" --output "$out/protocol"
for mode in original w4 w6; do
    "$py" scripts/run_mistral_quality.py evaluate --pilot "$pilot" --library "$lib" --protocol "$out/protocol" --mode "$mode" --output "$out/$mode"
done
"$py" scripts/audit_mistral_quality.py "$out"
"$py" scripts/check_mistral_quality_stream.py --root "$out" --pilot "$pilot" --library "$lib" --output "$out/native-link"
"$py" scripts/check_mistral_quality_tiles.py "$pilot" "$lib" --output "$out/tile-check.json"
```

Üç ham logit kümesi yaklaşık 375 MiB; ağırlıklar gibi Git dışındadır.
