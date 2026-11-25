# Mistral-7B: blok bazlı 4/6-bit seçim deneyi

**Ölçümden önce sabitlenen protokol, 25 Kasım 2026.** Mevcut Mistral paketleri,
aynı ortak FP32 ağırlıklar, 128×128 tile, group128. Ağırlıklar yeniden
kuantize edilmez. Bir bloğun yedi projeksiyonu birlikte W4 veya W6 olur.
Modelin tamamında W4 olan taban üzerine üçüncü aşamanın hizalı okuma
maliyetinin 8/32 veya 16/32'si kadar bütçe eklenir. 32 bloğun maliyetleri
manifestten eşit çıkmazsa bu seçici kullanılmaz. Çalışma zamanındaki seçici
GPU/RAM base önbelleği ayrı bir karardır; bit bütçesi KV bütçesi değildir.

- Veri: aynı sabit WikiText-2 raw revizyonu, Mistral tokenizer, BOS/EOS ekleme yok.
  Eğitim dosyasında 16, ayrı test dosyasında 32 eşit dilimin ortasından 129 ID;
  2.048 kalibrasyon ve 4.096 test hedefi. Yeni Mistral testi; corpus daha önce
  TinyLlama çalışmalarında kullanılmıştı. Eski Mistral validation çıktıları seçimde yok.
- Eğitimde önce özgün BF16 değerleri FP32 aritmetik ile çalıştır, 32 bloğun
  özgün çıkışlarını kaydet. W4 ve W6 için aynı ileri geçişte iki dal:
  birincisinde her bloğa özgün girdi verilir (yerel hata), diğerinde önceki
  kuantize bloğun çıktısı verilir (biriken hata). Ölçüt: pencere ve blok
  başına kare hata toplamı / özgün çıkışın kare toplamı. İlk ortalama bağıl
  RMS >0,10 katmanını ayrıca raporla; bu eşiği aşmak tek başına nedensellik değildir.
- Skor: 16 pencerede ortalama **yerel bağıl kare hata(W4) − hata(W6)**.
  En yüksek skorlu 8 veya 16 blok W6, geri kalanı W4; eşitlikte küçük indeks.
  İki liste test kaybı hesaplanmadan önce dondurulur. Kontroller: tüm W4,
  tüm W6, özgün ağırlık ve blok 0'dan başlayarak her dört/iki bloktan birini
  yükselten iki eşit-bütçe kontrolü. Başarı ölçütü: ilgili bütçede öğrenilen
  seçimin hem W4'ten hem eşit-maliyet kontrolünden daha düşük test NLL'si.
  W6'ya ne kadar yaklaştığı ayrı raporlanır. Sonucu gördükten sonra ayar değiştirilmez.
- Test: batch içindeki pencereler bağımsız, bağlam 128, eager FP32, TF32 kapalı.
  Toplam NLL ve PPL tüm hedeflerden; pencere bazlı eşlenik farklar saklanır.
  Bu tam WikiText, gerçek istek gecikmesi veya rakiplere üstünlük ölçümü değildir.
- Native bağlantı: kalibre edilmiş iki bütçede ilk/son test penceresinin ilk
  dört konumu gerçek SSD→RAM→GPU yolunda; tüm 32.000 logit `atol=rtol=0.002`
  ve argmax aynı olmalı. Gruplar, paket sayısı ve soğuk/ılık ağırlık baytları
  ayrıca kontrol edilir. KV GPU'dadır. Ölçüm, tüm 4.096 hedefin native yol
  üzerinden hesaplandığı anlamına gelmez.

## Sabit profiller: aynı baytta hangi bloklara öncelik verilmeli?

RTX 4090'da mevcut Mistral-7B paketlerini **değiştirmeden** ölçtük. Aşağıdaki
değerlerin her biri aynı 32 test penceresinin 4.096 sonraki-token hedefinden gelir.
Özgün satır BF16 checkpoint değerleriyle FP32 hesaplamadır. Tüm koşullardaki
GPU kayıpları ham logits'ten bağımsız NumPy/FP64 log-sum-exp ile yeniden hesaplandı
(her hedefte `rtol=atol=2e-5`). PPL düşükse daha iyi; son sütun tam sayı adettir.

| W6 yapılan bloklar (diğerleri W4) | PPL ↓ | Doğru top-1 / 4.096 | Özgün modelle top-1 uyumu / 4.096 |
|---|---:|---:|---:|
| Özgün, kuantizasyon yok | 11,6849 | 2.041 | 4.096 |
| Hiçbiri: tümü W4 | 124,2622 | 1.334 | 2.268 |
| 8, eğitim skoruyla | 994,2282 | 731 | 1.272 |
| 8, her dört blokta bir | 158,2943 | 1.231 | 2.123 |
| 16, eğitim skoruyla | 14,7451 | 1.945 | 3.315 |
| 16, her iki blokta bir | 16,2217 | 1.883 | 3.271 |
| Tümü W6 | 13,0516 | 1.984 | 3.616 |

Eğitim skorunun seçtiği bloklar (sıfırdan numaralı): 8'li için 0, 1 ve 26–31;
16'lı için 0, 1 ve 18–31. Yedi projeksiyonu birlikte W4'ten W6'ya yükseltmek her
blok için tam 368 ek okuma, 57.941.184 mantıksal ve 59.310.080 hizalı bayt.
16'lı profil hem W4'ü hem eşit baytlı kontrolü geçti: kontrole göre eşlenik
ortalama NLL farkı −0,09544; 32 pencerenin yalnız 16'sında daha iyi.
8'li profil ikisini de geçemedi: kontrole göre +1,83751; 14/32 pencerede daha iyi.
Dolayısıyla yerel duyarlılık sıralaması dil kaybını güvenilir biçimde sıralamıyor.
Üstünlük için istatistiksel veya modeller arası bir sonuç çıkarmıyoruz.

Ayrı eğitim metninde biriken bağıl RMS hata (pencere başına bağıl kare hata
ortalamalarının karekökü) zaten blok 0'da 0,10'u geçiyordu:
W4/W6 sırasıyla 0,460/0,133; blok 1'de 0,144/0,055, blok 31'de 7,728/0,300.
Bu tek bir kusurlu bloğun nedensel teşhisi değil. Önceki validation W4 PPL'si ile
buradaki test W4 PPL'si farklı metinlere ait: ağırlıklarda iyileştirme yapılmadı.

## Native yol: adım başına 4 GiB ile canlı karar

Seçici base önbelleği 256 MiB GPU + 256 MiB RAM. Sabit profil doğrulamasında
ilk ve son test penceresinin ilk dört konumunda **profil başına 256.000 logit**
ve sekiz argmax eşleşti. En büyük mutlak hata: 8'li için 0,00006009;
16'lı için 0,00013280. Her profil ayrı bir soğuk session ile başladı, ikinci
pencerede KV sıfırlandı ama ağırlık önbelleği sıfırlanmadı.

| Sabit profil | İlk forward: hizalı doğrudan okuma (B) | Isındıktan sonra / forward (B) |
|---|---:|---:|
| 8 seçili blok W6 | 4.270.325.760 | 3.767.009.280 |
| 16 seçili blok W6 | 4.744.806.400 | 4.241.489.920 |

Ayrı bir greedy üretimde bütçe **ileri adım başına 4.294.967.296 B**,
izin listesi W4, seçili 16 blok, W6. İlk adımda GPU ve RAM'de yer ayrılmış
ama içleri boştu: W4 çalıştı ve 3.795.845.120 B okudu. Sonraki altı adımda
gerçek doluluk 256/256 MiB idi: 16'lı profil çalıştı ve her adımda
4.241.489.920 B okudu. Her sıcak adımda 1.024 GPU ve 1.024 RAM isabeti vardı.
Bütçe tüm isteğin, NAND trafiğinin, toplam VRAM'in veya gecikmenin üst sınırı
değil; model kurulumundan sonra projeksiyonlar için uygulamanın doğrudan
okuduğu hizalı baytların sınırı. Embedding, normlar, çıktı katmanı, aktivasyonlar
ve aktif KV GPU'da; 224 projeksiyonun yoğun ağırlıklarının tamamı orada değil.

Girdi `The sky is` (4 ID), eklenen dört ID `[272, 3607, 354, 264]`,
metin ` the limit for a`. İlk dört girdi için prefill de tek konumluk adımlarla
yapıldığından toplam yedi ileri adım var. Tarihsel doğruluk referansı aynı
girdi ID'lerini KV kullanmadan topluca işler: her konuma **o konumda uygulanmış**
projeksiyon hassasiyetini verir, son profilin geçmişe uygulanmasını engeller.
Referans, native üretimin bir sonraki tokenını belirlemez. Yedi konumun
her birinde argmax aynı; 224.000 sonlu FP32 logitte en büyük mutlak fark
0,000020981 (kabul: `atol=rtol=0.002`). Ham diziler, hash ve dört token
ayrı bir okumayla yeniden doğrulandı.
Bu tek örnekten dinamik programın PPL'si çıkarılamaz. 8'liyi dışarıda bırakan
izin listesi olumsuz kalite sonucu görüldükten sonra yapılan mühendislik
kontrolüdür; yeni bir kör kalite karşılaştırması değildir.

## Kanıt ve yeniden çalıştırma

Ubuntu kanıt dizini: `/home/ilkergalipatak/harpq-mixed.IZ5ueW`. GeForce RTX 4090,
sürücü 580.178.04, PyTorch 2.7.1+cu126, nvcc 12.0, GCC 12, SM89, ext4/NVMe.
Bu çalışma gecikme veya throughput ölçümü değildir. Ham logits (~3,42 GiB), veri
ve ağırlıklar Git dışındadır. Yeni model indirilmedi.

| Dosya | SHA-256 |
|---|---|
| Girdi protokolü | `02f6f11509e7fe9855d9a772e2218862e9823e4f03ffa2ad1af6581ed52e94f0` |
| Testten önce dondurulan blok planı | `b4ad4b6f214b82c10364f83577cdb054cd392731ea7baa64d0a45b35bb8c93d2` |
| İki native kontrolü içeren kalite özeti | `1f4c52d306575c986a8eb13f8a572d7bdabc9c7ade9bbdc3367775199cc9c86c` |
| Canlı oturumun native kitaplığı | `c8ddcf19ea01eb8072bd5872d6aa78ad9454d5b0b8b4fd4129beeaa120f5cb66` |
| Canlı üretim raporu | `8e8a4edc9d0c2d095964895e3d88a2b494e92731939ae75a1fd642b0c8f79f50` |
| Tarihsel hassasiyet referans raporu | `aeda83c14ad570df4cae2534017785e6d89ddc109173c999642895fda4d89b8b` |

Test edilen kaynak `1859dd9`. Ubuntu'da temiz Git kopyasında değişen kaynaklar
çalıştırılan dosyalarla birebir karşılaştırıldı; girdi protokolü ve iki ID dosyası
yeniden üretildi ve aynı çıktı. Bağımsız kalite denetimi aynı sonuç JSON'unu verdi.
Mac ve Ubuntu: 264/264 Python testi, smoke ve iki golden geçti. Native: RTX 4090
26/26 (atlanan yok); Mac CPU 10 geçti, 16 donanıma özgü test açıkça atlandı.

Depo kökünden, mevcut Ubuntu pilot dizinleri ve açık CUDA/`io_uring` seçenekleriyle
derlenmiş **güncel** native kitaplıkla, yeni bir çıktı dizininde:

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
pilot=/home/ilkergalipatak/harpq-mistral.1EkKjY
assets=/home/ilkergalipatak/harpq-model-pilot.XXprIs
train=/home/ilkergalipatak/harpq-calibration.kDmHUl/collection/data/wikitext-2-raw-v1/train-00000-of-00001.parquet
test_data="$assets/assets/data/wikitext-2-raw-v1/test-00000-of-00001.parquet"
py="$assets/venv/bin/python"
lib=build/cuda/native/cuda/libharpq_torch_projection.so
out=$(mktemp -d -p /home/ilkergalipatak harpq-mixed-replay.XXXXXX)
opts=(--root "$out" --pilot "$pilot" --library "$lib")
"$py" scripts/mistral_mixed_inputs.py --pilot "$pilot" --train "$train" --test "$test_data" --output "$out/inputs"
"$py" scripts/calibrate_mistral_mixed.py "${opts[@]}"
"$py" scripts/evaluate_mistral_mixed.py "${opts[@]}" --original
"$py" scripts/evaluate_mistral_mixed.py "${opts[@]}"
for arm in cal8 cal16; do "$py" scripts/check_mistral_mixed_stream.py "${opts[@]}" --arm "$arm"; done
"$py" scripts/audit_mistral_mixed.py "$out" --native --output "$out/result.json"
"$py" scripts/check_mixed_occupancy.py "$lib"
"$py" scripts/generate_budgeted_mistral.py "${opts[@]}" --eligible w4 cal16 w6 --tokens 4 --output "$out/guarded-live"
"$py" scripts/verify_budgeted_generation.py "${opts[@]}" --trial "$out/guarded-live" --output "$out/guarded-oracle"
```
