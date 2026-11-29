# Mistral-7B: istek üzerine dolan sıkıştırılmış önbellek

## Ön kayıt

[Doğrulanmış native üretim](ANCHOR_NATIVE_DECODE.md) ile aynı model,
kalite tablosu, GPU 0, tek akış, boş paket önbelleği, dört tokenlık prompt
ve dört greedy çıktı. İki BF16 kaynak dizini native sürece kapalıdır.
Önbellek yalnız seçilmiş tam projeksiyon öneklerini tutar. Manifestten
yer ayırmak veri okumaz; ilk gerçek çağrı gelince paketler doğrulanır.
Tek oturum, sabit manifest ve hassasiyet tablosu. GPU isabetinde depolama
ve H2D yoktur; RAM isabetinde depolama yoktur, sıkıştırılmış veri pinned
staging üzerinden yeniden H2D gider. Aktif KV cihazdan çıkmaz.

Önceden sabitlenen yerleşim: hizalı dosya baytı / sıkıştırılmış bayt oranı
azalan sırada, eşitlikte matris adı; önce GPU, kalanlardan RAM. Bu basit
yöntem optimumluk iddiası taşımaz. Sırasıyla 2 ve 4 GiB gerçek cgroup
RAM tavanı, sıfır swap. Her bütçede yeni süreçte üç kol: önbelleksiz,
yalnız 512 MiB GPU, aynı GPU + 384 veya 2.304 MiB pageable host RAM.
Kotalar yalnız ağırlık önbelleğidir, tüm süreç için bellek tüketimi değildir.

| Önceden hesaplanan B/ileri geçiş | Doğrudan paket dosyası | Sıkıştırılmış H2D |
|---|---:|---:|
| İlk prefill (her kol); sıcak, önbelleksiz | 5.475.663.872 | 5.343.543.296 |
| Sıcak, yalnız GPU | 4.922.671.104 | 4.807.000.064 |
| Sıcak, GPU + 384 MiB RAM | 4.508.975.104 | 4.807.000.064 |
| Sıcak, GPU + 2.304 MiB RAM | 2.433.875.968 | 4.807.000.064 |

Başarı: her token ve her projeksiyonda gerçek kaynak, okuma ve H2D
beklenenle eşleşmeli. Süreç blok-okuma sayacı ayrıca kontrol edilir.
Üretilen 32.000 logitin tamamı önceki native kaydın ham özetiyle aynı
olmalı; o kayıt tam-geçmiş oracle ile bağımsız denetlenmiştir. Hiçbir
shard veya paket yeniden indirilmez. Bu test p95, güç, fiziksel NAND,
PCIe veriyolu trafiği veya toplam GPU tavanına dair kanıt değildir.

## GPU 0: tam modelde ne değişti?

İlk altı koşuda yukarıdaki tablonun dört satırı da **tam baytına kadar**
gerçekleşti. Soğuk prefill'de 224 projeksiyonun tamamı dosyadan beslendi.
Model yoğun olduğu için her decode tokenı hâlâ 224 projeksiyonu kullanıyor;
azalan, hesaplanan katman sayısı değil, **yeniden açılan ağırlık dosyaları**.
GPU kotalı kollarda 27 projeksiyon kalıcı olarak cihazda kaldı. 2 GiB host
sınırında 23'ü RAM'den, 174'ü dosyadan; 4 GiB sınırında 118'i RAM'den,
79'u dosyadan geldi. GPU-only kontrolünde 197'si dosyadan geldi.
Sıcak tokenda önbelleksize göre dosya baytı yalnız GPU ile %10,10;
GPU + RAM ile **%17,65 / %55,55** azaldı. H2D'deki %10,04 düşüşün
tamamı GPU önbelleğinden: CPU'daki bir isabet SSD okumasını engeller,
PCIe aktarımını değil. Soğuk dosya okumasında kazanç yok.

İlk seri: GPU havuzu gerçekte 536.543.232 B, host havuzları
401.408.000 / 2.414.870.528 B; matrisler bölünmediği için küçük
kota artıkları kullanılamadı. Birleşik kollarda host cgroup zirvesi
1.734.152.192 / 3.751.198.720 B. PyTorch CUDA rezervasyon zirvesi
1.688.207.360 B, önbelleksizde 1.151.336.448 B; bu **toplam VRAM**
ölçümü değil. Swap ve limit ihlali yok. Çıktı ID'leri
`[272, 3607, 354, 272]`; her konumdaki bütün float32 logit dosyaları
önceki native kayda bayt bayt eşit.

**Sayaç uyuşmazlığı saklanmadı.** İlk seride 2 GiB GPU+RAM kolunun
prefill'inde süreç `/proc/self/io:read_bytes` değeri 5.475.774.464 B;
224 projeksiyonun doğrudan paket okumalarından 110.592 B fazla. Diğer 23 ileri
geçişte fark tam sıfır. Süreç sayacı başka okumaları da kapsar; bu farkı
hangi dosyanın yarattığı belirlenmedi. Bu nedenle birinci seri **bütün
süreç okumaları eşit** denetiminden geçmedi (çıkış 1); paket, kaynak ve
çıktı denetimlerinden geçti. Bu okumalar WSL ext4 sanal aygıtındandır,
fiziksel NAND trafiği veya tek başına hız kanıtı değildir.

**Bağımsız tekrar:** Yeni süreçlerde altı kolun sırasını tam ters çevirdik.
224 projeksiyon × 4 geçiş × 6 koşu için kaynak/okuma/H2D ve çıktı
denetimleri yine geçti. Bu kez 24/24 geçişin süreç sayacı da tam eşleşti;
ilk serinin 110.592 B farkı tekrarlanmadı. İki serinin 36 sıcak
decode adımının 36'sında süreç okuması doğrudan dosya toplamına eşit.
Birleşik 2/4 GiB kollarının tekrar host bellek zirvesi
1.733.738.496 / 3.751.444.480 B. İki seri aynı kısa istemdir, farklı
metinlerde kalite veya gecikme tekrarı olarak sayılmaz.

Küçük, ayrı bir GPU 0 negatif kontrolünde üç sentetik projeksiyondan
yalnız ilk ikisine GPU/RAM'de yer ayrıldı. Dosyalar yokken kurulum
başarılı; ortadaki residual yokken base ile hesap doğru ve önbellek boş.
Residual geri geldiğinde tam önekler doğrulanıp ilk istekte yerleşti.
Okuyucu tamamen boş bir dizine yönlendirildiğinde GPU ve RAM isabetleri
yoğun NumPy referansıyla hâlâ eşleşti; ayrılmamış matrisin çağrısı
beklenen eksik base hatasını verdi. Asıl model dosyalarına dokunulmadı.

## Tekrar ve kanıt

- Kod `951d06b`. Ortam: [önceki native deney](ANCHOR_NATIVE_DECODE.md)
  ile aynı WSL2 Ubuntu 26.04, ext4, RTX 4090 GPU 0, sürücü 610.88,
  Torch 2.7.1+cu126, SM89; kernel değişmedi. Batch 1, 4 girdi + 3
  artımlı adım, FP32, TF32 kapalı. Zamanlama/ısınma yok; soğuk burada
  yalnız süreç içi ağırlık önbelleği demek. Model dosyaları git dışı.
- `run_anchor_decode.py native`: önceki iki-kaynak-izole başlatıcı,
  önceki komuta ek olarak `--gpu-cache-mib G --ram-cache-mib R`.
  Her cgroup için ayrı boş çıktı dizinleri: `none-2`, `gpu-2`,
  `both-2` ve benzer şekilde `-4`. Sıfır swap zorunlu. İkinci seri
  için 4→2 GiB ve both→gpu→none, yeni çıktı kökü.
- WSL: `$r/anchor-resident.fYELsX`; Mac: `build/anchor-resident-fYELsX`.
  İkinci seri her ikisinde `repeat/`. `scripts/audit_anchor_residency.py`
  sırasıyla seri dizini, mühürlü native denetim, kalite denetimi,
  paket manifesti ve `chosen.bin` alır. WSL/Mac bağımsız JSON'larının
  SHA-256 özeti ilk seri için `f0c45bb5cb7f71aa21e3cfd21324e21a813cad06790a606ba6b2a1379ebadd8f`
  (beklenen çıkış 1); tekrar için `0ecdc50cb68da5e1aae4817468ff5559c4daa103322f0734ae864a417dae91e2`
  (çıkış 0).
- GPU negatif kontrolü: `PYTHONPATH=src:scripts`, `HARPQ_RESIDENCY_CUDA_LIB`
  doğrulanmış `libharpq_anchor_fused.so` mutlak yoluna ayarlı, GPU 0 maskesi
  ve aynı çevrimdışı WSL ortamı; `python -m unittest discover -s tests -p test_anchor_residency_device.py`.
- WSL GPU testi açıkken 662/662 test geçti. Mac'te 661 taşınabilir test
  geçti, bu GPU testi açık gerekçeyle atlandı; CTest'te 13 geçti,
  20 platform testi atlandı. İki özgün shard'ın her baytı tekrar okundu:
  9.942.981.696 ve 4.540.516.344 B, ikisi de sabit revizyonun
  [SHA-256 değerleriyle](../src/harpq/mistral_spec.py) aynı; indirme yok.

**Sonraki karar:** [dondurulmuş sistem kapısı](CROSS_FAMILY_DECISION.md)
değişmedi. Q4_K_M karşısında aynı toplam RAM **ve** kanıtlanmış 2.560 MiB
GPU istemci sınırıyla TTFT, ortalama, p50 ve p95 gerekli. WSL'deki
PyTorch sayacını bu tavan yerine kullanma. Bu turda eski yerel Ubuntu
hostuna SSH zaman aşımına uğradı. Bu tek istemin tekrarından hız,
Q4_K_M'ye sistem üstünlüğü veya başka model ailesine geçiş sonucu çıkmaz.
