# Mixtral: eşit VRAM ile E6 yerleşimleri için decode gecikmesi

**GPU 0 sonucu:** Aynı 768 decode konumu ve aynı 1.280 MiB paket önbelleğiyle
yeni yerleşim, iki çalıştırma sırasının ikisinde de ortalamayı düşürdü.
Sürekli V/O-W6'da **%8,25**, V/O W6→W4'te **%13,01** daha düşük ortalama
gecikme ölçüldü. İyileşme yavaş tokenlarda belirgin; medyan iki yolda da
biraz yükseldi. Aşağıdakiler GPU'da ölçülen kısmi model yolu süreleridir.

| Decode metriği (eski → yeni) | Sürekli V/O-W6 | V/O W6→W4 |
|---|---:|---:|
| Ortalama, ms/token | 143,33 → 131,51 | 145,71 → 126,76 |
| Ortalama kazanç, ms/token (%95 eşlenmiş aralık) | 11,83 [2,87; 21,41] | 18,95 [9,69; 28,81] |
| Hız çarpanı | 1,090× | 1,150× |
| Medyan, ms/token | 98,51 → 102,05 | 94,25 → 100,40 |
| p95, ms/token | 338,20 → 220,87 | 338,43 → 215,05 |
| Yalnız decode okuması, B / 768 konum | 12.390.891.520 → 8.850.636.800 | 14.400.225.280 → 8.467.906.560 |
| Decode okuma düşüşü | %28,57 | %41,20 |

İlk/ikinci tur ortalamaları: sürekli eski 143,44/143,23; sürekli yeni
131,31/131,71; geçişli eski 145,91/145,51; geçişli yeni 126,94/126,58 ms.
%95 aralıkları sıfırı dışlıyor. İki turda da baytlar token token aynı.
Prefill tüm geçişlerde ayrı ölçüldü: eski yerleşimde 2.162.360.320 B,
yeni yerleşimde 1.492.582.400 B. Decode'a eklendiğinde önceki izli GPU
deneyinin prefill+decode toplamlarını tam olarak veriyor.

**Neden medyan artarken ortalama düştü?** Aynı pozisyonları okuma farkına
göre eşlediğimizde, sürekli W6'da daha az okuyan 126 pozisyon ortalama
195,16 ms hızlandı; daha çok okuyan 159 pozisyon 103,09 ms yavaşladı;
eşit okuyan 483 pozisyonda fark −1,83 ms. Geçişli yolda karşılıkları
147 pozisyon −195,65 ms; 151 pozisyon +101,36 ms; 470 pozisyon −2,35 ms.
Bu, E6'nın pahalı tekrar okumalarını kaldırırken maliyetin bir bölümünü
E3'e taşıyan yerleşimle tutarlı. I/O'nun izole kritik-yol süresi değildir.

## Ölçülen yol

Amaç, [eşit bütçe deneyindeki](MIXTRAL_E6_EQUAL_BUDGET.md) daha az paket
okumasının, aynı hesap ve gerçek girdide daha kısa token süresine dönüşüp
dönüşmediğini sınamak. İki yerleşimde de blok 0 E6 W6; Q/K ve diğer
uzmanlar W4. V/O ayrı ayrı (a) sürekli W6 ve (b) prefill W6 → decode W4.
Eski: attention başına 64 MiB, uzman başına 144 MiB. Yeni: iki attention
50'şer, E3 100, E6 216 MiB. İkisinde de toplam paket rezervasyonu 1.280 MiB,
RAM ağırlık önbelleği sıfır. Yeni shard yok; ilk yerel shard yalnız embedding
satırları için, doğrulanmış yerel paketler blok hesapları için açılır.

İstek batch 1. Önceden kaydedilen 24 metin aynen ve aynı sırada: 6 prefill
ve ardından 32 sabit gerçek token. Her tam geçişte **768 decode ölçümü**;
24 prefill, 768 sayısına dahil değil. Her yerleşim ve V/O yolu iki kez
çalıştırılır. İlk tur: sürekli/eski, sürekli/yeni, geçişli/yeni, geçişli/eski.
İkinci tur bunun tersi. Her geçişten önce ayrı oturumlarda ilk pencereden
6 prefill + 4 decode ısınması yapılır, sonra bu oturumlar kapatılır. Ölçüm
yeni, boş paket önbelleğinde başlar. Ağırlıklar 24 pencere arasında önbellekte
kalır; K/V her pencerede sıfırlanır. Host/SSD önbelleği zorla boşaltılmaz.

Kronometre: hazır GPU embedding ve hassasiyet planı, ön senkronizasyon,
`perf_counter_ns` başlangıcı → blok 0 attention, router, seçilen FFN'ler
(gerçek SSD ve H2D yolu), blok 1 attention, router ve GPU top-2 →
`torch.cuda.synchronize()` → bitiş. Böylece CPU'nun I/O beklemesi ve GPU
tamamlanması da ölçülür. Dosya yazma, zamanlayıcı için eklenen doğruluk
kontrolleri, cihaz telemetrisi ve sayaçların adımlar arası farkı zaman
aralığının dışında. Normal paketli çalıştırıcının kendi sayaçları/korumaları
korunur. Pencere kurulumu ve embedding hazırlama hariçtir. Bunlar **iki
blok arasındaki router'a kadar** sürelerdir; tüm Mixtral, dil-modeli
başlığı, token örnekleme, TTFT veya sunucu inter-token latency ölçülmedi.

## Yöntem ve doğrulama

- WSL2 Ubuntu, Linux 6.6.87.2-microsoft-standard-WSL2, ext4, fiziksel
  GPU 0 NVIDIA RTX 4090, sürücü 610.88, PyTorch 2.7.1+cu126, Transformers
  4.51.3, deterministik eager FP32, TF32 kapalı. Güç/saat kilidi uygulanmadı.
- Önceki Release/sm89 nesneleri, yalnız `trace_pack_submit.cpp.o` ve
  `--wrap=io_uring_submit` çıkarılarak bağlandı. İzsiz kütüphane SHA-256:
  `5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c`.
  Ölçümde CPU profiler, strace ve paket başına iz yazımı yok. Model
  dosyaları, hassasiyet, kota, runtime ve native sayaç semantiği aynı.
- Ana ölçüt aritmetik ortalama ms/decode tokenı. p50 ve p95, her yerleşimde
  iki tekrardaki tüm token sürelerinin yüzdelikleri. Hız çarpanı =
  eski ortalama / yeni ortalama. Önceden belirlenen kanıt ölçütü: her iki
  çalıştırma sırasında da ortalama düşmeli ve yeni−eski ortalama için
  eşlenmiş pencere yeniden örnekleme aralığının üst ucu sıfırın altında
  kalmalı. Tohum 620294, 24 pencere, 10.000 çekiliş. Bir pencerenin 32
  tokenı ve iki tekrarı birlikte kalır. Aralık bu panel ve çalıştırmalar
  içindir; tek cihazdaki iki tekrar sistemler/günler arası belirsizliği ölçmez.
- Ham kayıtlardaki her konumun top-2 kümesinin sırası dahil eşleşmesi,
  tüm blok 1 router logitlerinin ve blok 0 uzman girdilerinin özeti, her
  grubun native sayaçları önceki izli deneyle karşılaştırılır. İz kapalıdır;
  çalışma zamanı bayt sayaçları önceki doğrudan paket iziyle aynı toplama
  ulaşmalıdır. Bayt, WSL'deki hizalı doğrudan okuma boyudur; NAND sayacı değil.

Sekiz tam geçişin tümü bu kontrollerden geçti (6.144 decode süresi, 768
benzersiz konum). WSL ve Mac CPU denetimleri byte düzeyinde aynı raporu verdi;
ikisinde de 623 taşınabilir test geçti. Mac native doğrulamada 13 test geçti,
20 platform testi açıkça atlandı. WSL kanıtı: `$r/e6-clock.lqHZpI/`.
Küçük ham kayıtlar ve denetim kopyası Mac'te `build/e6-clock-lqHZpI/`.
Sonuç SHA-256: `72e9233a4ff5913efc18e918eb100c097034102968462c8e15a305f35a7f8354`;
denetim: `bf095d85e8bf508d7aac259681c6893145691c4eecbcd2eec4050934a404b5ee`.

## Yeniden çalıştırma

[WSL çevrimdışı ortamı](MIXTRAL_TOKEN29.md#kanıt-ve-yeniden-üretim) ve
önceki yerel model paketleriyle, proje kökünde (`6323f41`):

```sh
out=$(mktemp -d "$r/e6-clock-repro.XXXXXX")
py="$r/model-venv/bin/python"
bash scripts/relink_mixtral_wsl_clock.sh "$r" "$out/libharpq_clock.so"
"$py" scripts/run_mixtral_e6_clock.py --lib "$out/libharpq_clock.so" \
  --reference "$r/e6-budget.bLIgcR/run1" --panel "$r/e6-heldout.cn7F3D/panel" \
  --meta "$r/first-shard-rebuild.KTswJZ/meta" --first "$r/assets/model-00001-of-00019.safetensors" \
  --packs "$d/packs" --base-package "$r/assets/package" --out "$out/run1" \
  >"$out/clock.log" 2>"$out/clock.stderr"
"$py" scripts/audit_mixtral_e6_clock.py "$out/run1" "$r/e6-budget.bLIgcR/run1"
```
