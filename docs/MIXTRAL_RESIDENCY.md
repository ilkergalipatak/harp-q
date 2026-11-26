# Mixtral: sabit toplam uzman belleğinde hangi ağırlıklar yerinde kalmalı?

## Sayımdan önce sabitlenen karşılaştırma

[Doğrulanmış XSum ve WMT16 üretim izleri](MIXTRAL_DECODE_ROUTES.md) aynen
kullanılır: iki görevin tüm satırları, 32 katman, yalnız ilk EOS öncesi en
çok 16 decode konumu. Bu ayrıca toplanmış kör veri değildir; önceki çalışmada
iki-koltuk açılış toplamları görüldü. Yeni sonuç karşı görevde yerleşimdir.

- Modelin tamamı için 16 ve 32 adet eşit büyüklükte **uzman tutma yeri**.
  Önceki native ayarlarda yer başına ayrılan 256 MiB üzerinden 4/8 GiB
  ağırlık rezervine karşılık gelir. Geçici aktarım/çalışma alanı, attention,
  KV ve ortak ağırlıklar dahil değil. Gerçek süreç VRAM tavanı değildir.
  Tutmak için yeri olmayan uzman da diskteki kaynaktan çalıştırılır, sonra
  bırakılır. Yükleme ve saklama ayrı kararlardır.
- Sabit kol: aynı toplam bütçede, görev üzerinde en fazla **tekrar erişim**
  sağlayan katman–uzman kimlikleri. İstekler soğuk ve bağımsız; ilk
  çağrı her zaman kaçırır, ön yükleme veya istekler arası taşıma yok.
  Son-çift kolu: seçilen katmanlarda sadece önceki token'ın iki uzmanı
  korunur, diğer katmanlarda hiç tutma yoktur. En yüksek tekrar yararı
  veren katmanlar eğitim görevinde belirlenir.
- Karma kol: her katmanda ya 0–8 sabit uzman ya da iki yerlik korumalı
  son çift. İki düzen aynı katmanda birleştirilmez. Tam tamsayı bütçesinde
  eğitim isabetini ençoklayan plan; bağlarda az sayıda dinamik katman,
  sonra deterministik kod sırası. Her kolda tam aynı sayıda yer ayrılır.
  XSum'da seçip WMT16'da değişmeden ölç, sonra görevleri tersine çevir.
- Ölçü: soğuk ilk yüklemeler dahil **uzman ağırlığının hazır olmadığı
  çağrı sayısı**. Adayın aynı bütçedeki iki kontrolün daha iyisine göre
  azalma oranı dört hücrenin her birinde en az %1 olursa native pilotu
  bu politika için ileri taşı. Aksi halde aynı izlerde yeni eşik/yerleşim
  arama. Her görev için tüm istekleri birim alarak 1.000 eşlenik yeniden
  örneklemede iki ayrı kontrolle farkı raporla; bunlar arşivler arası
  güvence değildir. CPU tekrar sayacı ve RTX üstünde her adımda bellekteki
  kimlikleri gerçekten güncelleyen bağımsız simülasyon her istek ve
  katmanda anlaşmalı. Bu turda ağırlık aktarım hızı, PPL veya tam model
  üretimi ölçülmez.

## RTX 4090 sonucu: karma yerleşimi çalışma zamanına ekleme

XSum'da 11.334, WMT16'da 10.000 istek; EOS öncesi sırasıyla 10.943.104
ve 10.233.664 uzman çağrısı. Toplam **21.176.768 çağrı** iki bütçe ve üç
kuralda karşılaştırıldı; kollar aynı gözlemleri tekrar kullanır. CPU ve
CUDA isabet sayıları her isteğin her katmanında eşleşti. Tabloda uzman
**bellekte olmadığı için** gereken yükleme sayısı var; küçük sayı daha iyi.

| Yerleşimi seç → sına | Yer | Sabit uzmanlar | Önceki çift | Karma | Karma, önceki çifte göre yükleme azalması (%95 eşlenik aralık) |
|---|---:|---:|---:|---:|---:|
| XSum → WMT16 | 16 | 9.620.361 | 9.164.183 | 9.164.183 | %0 [0; 0] |
| XSum → WMT16 | 32 | 9.108.707 | 8.167.751 | 8.167.751 | %0 [0; 0] |
| WMT16 → XSum | 16 | 10.319.265 | 9.823.593 | 9.883.337 | −%0,608 [−0,618; −0,599] |
| WMT16 → XSum | 32 | 9.771.787 | 8.829.096 | 8.901.306 | −%0,818 [−0,830; −0,804] |

Sadece sabit listeye göre karma plan dört sırada %4,742, %10,330,
%4,224, %8,908 daha az yükleme isterdi (eşlenik aralıklar sırasıyla
[%4,715; %4,771], [%10,283; %10,378], [%4,195; %4,251],
[%8,859; %8,956]). Ancak daha güçlü basit kontrol dört sırada da önceki
çifttir. XSum'da öğrenilen karma plan iki bütçede de **birebir aynı
önceki-çift planını** seçti. WMT16'da öğrenilen plan iki yeri sabit
uzmanlara ayırdı; bu seçim XSum'a taşınınca 59.744 / 72.210 ek yüklemeye
mal oldu. Daha karmaşık karar bu görevler arasında avantaj getirmedi.

**Karar:** önceden belirlenen dört hücrede ≥%1 kuralı **0/4**.
Karma politikayı native yola ekleme, aynı iki arşivde tekrar ayarlama.
Önceki çift, tüm cache algoritmalarına karşı en iyi değil; yalnız
buradaki iki kontrolün iyisi. Kısa soğuk isteklerden uzun sürekli servise
ve farklı model ağırlıklarına genelleme yok. Bu sayımlardan hız, bayt
veya dil kalitesi üstünlüğü çıkarılamaz.

### Kanıt ve yeniden çalıştırma

Ubuntu 24.04.4, RTX 4090 (sürücü 580.178.04), Torch 2.7.1+cu126. Native
ağırlıklar veya KV okunmadı. Ön kayıt ve seçim algoritması `b8991c9`,
koşu `ef02b1b`. Deney dizini: `/home/ilkergalipatak/harpq-residency.wQHP9r`.
Mac ve Ubuntu'da 564 Python testi. Çıkış dosyaları yeni olmalı:

```sh
R=/home/ilkergalipatak/harpq-residency.wQHP9r
D=/home/ilkergalipatak/harpq-decode-routes.qeKTeb
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$R/measure"
export PYTHONPATH=src:scripts OMP_NUM_THREADS=2
for task in xsum wmt16; do
  "$PY" scripts/mixtral_residency.py fit "$task" "$D/sources" "$R/$task-fit-replay.json"
done
"$PY" scripts/mixtral_residency.py score xsum "$D/sources" "$R/xsum-score-replay.json" \
  --trace "$D/decode.json" --plan "$R/wmt16-fit-replay.json" \
  --digest 3497e2312376e54bf048241bfaf9c24ed172292ee503f03172242cb006e52ac3
"$PY" scripts/mixtral_residency.py score wmt16 "$D/sources" "$R/wmt16-score-replay.json" \
  --trace "$D/decode.json" --plan "$R/xsum-fit-replay.json" \
  --digest 08cb7d07548f8d59184c02a7f6d19512816b367a9c816e2ab12adfdb30108fd5
```

XSum üzerinde ölçüm SHA-256:
`b59e0fb417efc8a3265347a0072d870b2c26187bffd165b82ff3ff901f551457`;
WMT16 üzerinde ölçüm:
`0da09d67f34bfb69443c167aa786f888a8c493cf9758b3a9d6b33468765af3d9`.
Her biri diğer görevin yerleşim SHA'sını, önceki iz makbuzunu ve istek
bazında eşlenik yükleme dizisinin özetini de içerir.
