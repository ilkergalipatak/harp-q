# Mixtral: W6 → W4 geçişinin ilk üç blok boyunca etkisi

## Doğrulanmış sonuç — RTX 4090 GPU 0, 29 Kasım 2026

**İlk üç gerçek blokta W6→W4'ün sürekli W6'ya göre ek hatası büyümedi, azaldı.**
Birincil fark Δ₂ − Δ₀ = **−0,02056**; sekiz istek üzerinden eşlenmiş %95
bootstrap aralığı **[−0,02360; −0,01749]**. Sekiz isteğin sekizinde de
blok 2'deki ek hata blok 0'dakinden küçüktü. Her katmanda ve her politikada
aynı 448 decode konumuna eşit ağırlık verildi; ısınma ve prefill skora dahil değil.

| Blok çıkışı | Sürekli V/O-W6 | Prefill W6 → decode W4 | Ek hata Δ (eşlenmiş %95 aralık) |
|---|---:|---:|---:|
| 0 | 0,17237 | 0,20681 | +0,03445 [0,03216; 0,03694] |
| 1 | 0,17632 | 0,20771 | +0,03139 [0,02849; 0,03544] |
| 2 | 0,23200 | 0,24589 | +0,01389 [0,01057; 0,01758] |

Ölçü, **aynı bloktaki BF16 çıktısına göre token başına göreli L2**; dil doğruluk
yüzdesi değil. Ortalama komşu farkları: Δ₁ − Δ₀ = −0,00306
[−0,00507; −0,00056]; Δ₂ − Δ₁ = −0,01749 [−0,01952; −0,01543].
Ortalama her iki geçişte azaldı; tek tek isteklerin hepsi her geçişte azalmadı
(bir istekte blok 0 → 1 farkı yükseldi). Her iki politikanın da BF16'ya göre
hatası blok 2'de blok 0'dan **daha yüksek**. Küçülen şey bu iki hata
arasındaki mesafe; W4'ün W6 kadar doğru olduğu veya modelin hatayı düzelttiği sonucu çıkmaz.

**Doğrulama.** BF16, iki bağımsız yoğun kuantize yürütme ve iki gerçek paketli
yürütme tamamlandı. Isınma dahil iki politika × dokuz istek × üç blok = 54
paketli blok çıkışında sıralı top-2 yoğun referansla tam eşleşti;
hidden/router/K/V ön kayıtlı birleşik mutlak/göreli tolerans içinde kaldı.
Her kol kendi CUDA aktivasyonunu sonraki bloğa taşıdı; giriş ve çıkış özetleri
eşleşti. Her iki kolun prefill aktivasyonları ve KV'si birebir aynıydı.
Doğrudan okuma izleri seçilen uzman, aşama, dosya kimliği, ofset ve uzunlukla
tam eşleşti. Her iki kolda blok 0'ın 448'er hata değeri önceki deneyle birebir
aynıydı. Sonuçlar bağımsız bir FP64 ham çıktı hesabıyla da doğrulandı.

**Tekrar üretim.** WSL2, fiziksel RTX 4090 GPU 0
(`GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`), PyTorch 2.7.1+cu126.
Çalıştırıcı ve testler: `ce1f687597245702b8d18437f0d28ffc52cd568d`;
kaydedilmiş yedi kaynak dosyasının SHA-256'sı Mac'teki kopyalarla aynı.
GPU koşusundan önce WSL'de 600 taşınabilir test geçti.
WSL deney kökü: `~/harpq-wsl-preflight.LPsJWC/depth-012.umUm6K/`,
kanıt alt dizini `evidence.OoV4m5/`. Paket listesi `packs/pins.json`
SHA-256: `51b0f7612bfc584a988d67ac18c0dc224429cfd5c2640a92b39790f26ebd873c`.
`audit.json` ve aynı koşunun çevrimdışı `replay.json` çıktısı bayt düzeyinde
aynı; SHA-256: `7fa3de206b6e073bccd392ec4cf9d1e42ed7515a8acb05cf62551c9d2f1330de`.
Küçük kanıt kopyaları Mac'te `build/mixtral-depth-OoV4m5/` altında;
ağırlıklar ve büyük izler Git dışında. Mevcut doğrulanmış paketlerle yeni,
ayrı bir koşu başlatma komutu kaynak ağacının kökünden:

```sh
base="$HOME/harpq-wsl-preflight.LPsJWC"
bash scripts/run_mixtral_depth_wsl.sh "$base" "$base/depth-012.umUm6K" GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
```

Bu pilot yalnız ilk 3/32 blok ve aynı sekiz öğretmen zorlamalı girdi için
geçerli. Sonraki bağımsız doğrulamada yeni metinler ve daha derin bloklar
kullanılmalı; bu koşudan perplexity, üretim kalitesi veya hız iddiası çıkarılmadı.

## Önceden belirlenen deney

**Ön kayıt, 29 Kasım 2026.** Aşağıdaki ölçütler çok katmanlı GPU çıktıları görülmeden belirlendi.
[56 adımlık ilk blok deneyinin](MIXTRAL_LONG_DECODE_WSL_RESULT.md) sonuçları zaten biliniyor.
Bu paneli yeniden kullanmak eşlenmiş karşılaştırma sağlar; bağımsız veriyle doğrulama değildir.

## Kaynak ve indirme sınırı

WSL'de paketlemede kullanılan indeksin SHA-256'sı
`a8f30ebfaf569d5cc6358a32009342a3e73d4553a340cc38a6319457d9dc13e6`.
Bu indeks ve mevcut ilk shard'ın safetensors başlığı şunu gösteriyor:

| Gerçek blok | İlk shard'daki tensörler | İkinci shard'daki tensörler |
|---|---:|---:|
| 0 | 31 | 0 |
| 1 | 19 | 12 |
| 2 | 0 | 31 |

Blok 1'de eksikler iki RMSNorm ve uzmanlara ait on matristir. Bunlar başka katmandan
kopyalanamaz; eksik uzmanları router'dan çıkarmak da karşılaştırmayı değiştirir.
Giriş embedding'i ilk shard'dadır. Deney için tek yeni kaynak,
[sabit revizyondaki ikinci shard](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/model-00002-of-00019.safetensors):
4.983.004.016 bayt, resmî LFS SHA-256
`ae019aa5319535c0f14629cc009da551e86ec385315bf4bb871f23547ad4fa59`.
Ön kontrolde indirme yapılmadı. Sonraki kullanıcı onayıyla yalnız bu dosya
WSL ext4'e indirildi; paketlemeden önce boyut ve SHA-256 yukarıdaki değerlerle eşleşti.
Blok 0 paketi yeniden kullanıldı.
Mevcut tek blok paketi 1,58 GB; aynı geometriyle iki ek paket yaklaşık 3,16 GB.
Bunlar ağ trafiğine ek **yerel** dosyalardır. Yeni dosya + iki paket yaklaşık
8,15 GB; geçici dosyalar, izler ve çıktılar ayrıca yer ister.

## Ölçüm planı (sonucu görmeden)

1. Aynı sekiz sabit isteği, istek başına 6 prefill + 56 decode tokenını ve hariç tutulan
   ısınmayı kullan. Yalnız fiziksel GPU 0. BF16 kaynak, sürekli V/O-W6 ve prefill
   V/O-W6 → decode V/O-W4 kollarını aynı sıradaki **gerçek 0 → 1 → 2** bloklarından geçir.
   İki kuantize kolda Q/K ve uzmanlar W4; norm, gate ve giriş ortak kaynaktan.
   Her kol kendi önceki blok çıktısını bir sonraki bloğa besler; kendi KV geçmişini GPU'da tutar.
   Her katmana BF16 girdisini yeniden vermek derinlik boyunca birikimi siler.
2. Her token ve her blok çıkışında BF16'nın **aynı bloktaki** çıktısına göre göreli L2 hesapla.
   Her istek ve katman için 56 decode konumunun ortalamasını al.
   Katman başına ek hata Δ = hata(geçiş) − hata(sürekli W6).
   Birincil karşılaştırma **Δ₂ − Δ₀**: aynı isteklerin farklarını al, sekiz istek
   üzerinden eşlenmiş %95 bootstrap aralığı ver (10.000 tekrar, tohum 20261129).
   Alt uç sıfırdan büyükse net derinlik artışı; üst uç sıfırdan küçükse net azalış;
   sıfırı içeriyorsa yön belirsiz. Net artışı monoton artış diye yorumlama:
   üç Δ'yı ve iki komşu farkı ayrıca göster. Erken/geç zaman dilimleri ikincildir.
3. Her kol ve katmanda paketli çıkışları bağımsız yoğun kuantize yürütmeyle
   doğrula: sıralı top-2 tam eşleşme, hidden/router/K/V için
   `atol=rtol=0.002`, sonlu değerler, seçilen uzman ve aşamalara ait gerçek
   okuma izleri. Blok 0'ın aynı paneldeki önceki ölçümünü kontrol noktası olarak
   kullan. Kaynak, giriş zinciri, oracle ya da paket denetimi geçmezse kalite sonucu yayınlama.

Bu **ilk üç blokta, sabit tokenlarla** derinlik deneyidir; 32 katman, nihai
logitler, serbest üretim, perplexity veya gecikme hakkında sonuç vermez.
