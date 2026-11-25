# Mistral-7B: sabit bütçede seçici temel paket saklama

## Ölçümden önce belirlenen deney

25 Kasım 2026, [sabit W4 Mistral pilotu](MISTRAL_STREAMING_PILOT.md), aynı paketler,
referans dosyası, prompt, yedi forward ve dört bağımsız greedy token. Ağırlık indirme yok.
Üç kol: **Z** sıfır-cache, **D** eski talep/eviction, **S** seçici base.
D ve S'nin her birinde **256 MiB GPU + 256 MiB RAM**: her tier 1.024 adet 256 KiB slot.
Tek zorunlu transfer slotu/tier bütçeden ayrıdır. S, değişmez katalogdaki mevcut base
paketlerini mantıksal boyuta göre azalan, eşitlikte matris ID'si ve chunk numarasına
göre artan sıralar; ilk grubu GPU, sonraki ayrık grubu RAM için seçer. Açılışta ön
yükleme yapmaz. İlk talepte doğruladıktan sonra saklar. Residual'lar ve diğer
base'ler aynı bütünlük/hesap yolundan geçer ama saklanmaz. Aktif KV GPU'da kalır.
Bu politikaya otomatik kalite ayarlama veya router tahmini denmez.

* Doğruluk: her kolda çıktı, sabit yoğun referansla aynı dört ID ve aynı toleransta
  224.000 logit; ayrıca önceki paketli logit dosyasıyla bit düzeyinde eşit olmalı.
* Soğuk ilk forward: Z ve S'de 23.552 talep, 3.795.845.120 B hizalı okuma,
  3.708.235.776 B ağırlık H2D, isabet yok. Kalan altı forward'ın **her birinde**
  S için tam 1.024 GPU + 1.024 RAM isabeti ve tahliye yok. Manifestteki 1.024 ×
  261.140 / 262.144 B ve 1.024 × 226.324 / 229.376 B (mantıksal/hizalı) base'den
  beklenen: **3.292.528.640 B** doğrudan okuma, **3.209.072.640 B** mantıksal
  SSD ve **3.440.828.416 B** H2D. D'nin isabet sayısı sonuçtan okunur.
* Profilsiz zamanlama: bağımsız süreçler, kurulum hariç, aynı seed ve batch=1,
  warm-up=0 (cache ilk talepte dolar). Üç sıra: Z-D-S, D-S-Z, S-Z-D. Her kolda üç
  ayrı üretim; üçer ITL içinden koşu medyanı; karşılaştırma birimi token değil
  bağımsız koşu. Aynı turdaki Z ve D'ye göre değişimleri ayrı raporla. Tüm
  koşuların sayaçları ve tokenları kendi doğruluk koşusuyla eşleşmeli.
* Birincil hedef aynı bütçede D'ye göre ≥%10 daha az hizalı SSD baytı ve daha az
  H2D. Gecikme keşifsel: S her üç turda da karşılaştırma kolundan hızlı değilse
  tutarlı hızlanma iddia etme. Üç turla p95, yayına hazır latency veya model
  kalitesi iddiası yok. Ham O_DIRECT baytları NAND trafiği değildir.

## RTX 4090: doğru çıktı ve gerçek ağırlık trafiği

Farklı süreçlerde üretilen Z, D ve S logits dosyaları önceki native sonuçla
bit düzeyinde aynı (`34d9266b865f0f2c1fe94b7275f02bf89ef052d4121f4a580e9153bd1793d611`).
Üç kolda da dört ID `[272,3607,354,272]`, referanstan maksimum logit farkı
1,62125e-5. İlk adımda H2D veya SSD tasarrufu **yok**. Aşağıdaki değerler,
sonraki altı adımın her birinde ölçüldü; tüm kollar 23.552 paket işledi.

| Kol | GPU/RAM isabet | Hizalı doğrudan okuma B | Mantıksal SSD B | Ağırlık H2D B |
|---|---:|---:|---:|---:|
| Z: 0/0 | 0 / 0 | 3.795.845.120 | 3.708.235.776 | 3.708.235.776 |
| D: 256/256 MiB | 0 / 0 | 3.795.845.120 | 3.708.235.776 | 3.708.235.776 |
| S: 256/256 MiB | 1.024 / 1.024 | 3.292.528.640 | 3.209.072.640 | 3.440.828.416 |

Eşit bütçede S, geçiş başına SSD'den **480 MiB (%13,26)** ve H2D'den
**255,02 MiB (%7,21)** tasarruf etti. RAM isabeti disk okumasını kurtarır,
GPU aktarımını değil. S, seçilmeyen paketler için retention/eviction kararı da
çalıştırmaz; gecikmenin ne kadarı daha az I/O, ne kadarı daha az politika
işi, bu deneyden ayrıştırılamaz. İlk adım dahil yedi adımın toplam trafiği ile
ısınmış tek adımı karıştırmamak gerekir. Ölçüm çevrimiçi doğrulama durumlarını
devre dışı bırakmadı. Ayrıca gerçek CUDA üzerinde küçük fixture'da 24 projeksiyon:
üç yol, dört prefix, mevcut veya eksik refinement. NumPy uyumu ve eksik
refinement durumunda base ile yürütme geçti.

## Ayrı zamanlama: dokuz taze süreç

Her hücrede saniye cinsinden **TTFT / üç ITL'nin medyanı** var.
Birinci token dört prompt forward'ından sonra gelir; dördünü de soğuk
addetme: S ilk forward sonrasında paketleri kullanabilir.

| Tur ve sıra | Z, cache yok | D, talep cache'i | S, seçici base |
|---|---:|---:|---:|
| 1: Z-D-S | 17,825 / 4,441 | 23,503 / 5,917 | 15,621 / 4,164 |
| 2: D-S-Z | 17,838 / 4,462 | 23,465 / 5,905 | 15,774 / 4,192 |
| 3: S-Z-D | 17,950 / 4,461 | 22,777 / 5,904 | 15,704 / 4,178 |

Tur içinde eşleştirilen üç ITL azalması: D'ye göre **%29,63 / %29,01 /
%29,24**; Z'ye göre **%6,24 / %6,04 / %6,34**. D'nin büyük bütçesi bu
sıralı erişimde kazanç getirmedi; sıfır-cache eski politikadan hızlıdır.
Negatif kontrolü atmak S'nin pratik kazancını olduğundan büyük gösterirdi.
Tüm zamanlamaların tokenları ve her forward'ın sayaçları kendi doğruluk
koşusuyla birebir eşleşti. Koşul başına yalnız üç tekrar vardır;
bu değerlerden p95, güven aralığı veya bağımsız donanım sonucu çıkarılmadı.
Zamanlamada başka model GPU'da çalıştırılmadı. İkinci S koşusunun son bölümünde
başka bir süreç CPU'da küçük doğrulama metnini tokenleştirdi; host tamamen
izole değildi. Bu koşuyu atmadık. Hangi sebebin hangi süre payını kurtardığına
dair component profili yoktur.

**Yeniden denetim.** Ubuntu kökü `/home/ilkergalipatak/harpq-residency.nHKSPK`;
önceki değişmez paketler `/home/ilkergalipatak/harpq-mistral.1EkKjY`. Kaynak
`68bc4c6`, temiz klon ile kaynak karşılaştırıldı. CUDA kitaplığı SHA-256
`892d7bbec5ddff3d5f326c6f46700f6fe423af86b68a5fc6f745a76c5729f9f9`.
Ham her TTFT ve üç ITL, süreç RSS ve PyTorch tahsisi, soğuk/ılık denetim
kayıtları deney kökündedir. Temiz kopyada tekrar oluşturulan sonuç JSON'u
`verified-result.json` ve `result.json` aynı SHA-256:
`4a2d8bd71618c3d02517d0d2afb9874d1389b20f482242eef22a0cef720c92c6`.
GPU/format: RTX 4090, sm_89, sürücü 580.178.04, Ubuntu 24.04.4,
nvcc 12.0.140, GCC/G++ 12, Torch 2.7.1+cu126, Samsung 980 PRO 2TB/ext4.
Eager FP32, TF32 kapalı, batch=1. Hash taraması ve kurulum TTFT dışında.
Ubuntu'da native testler 26/26, atlama yok. Mac CPU-only: 10 geçti,
16 platform testi açıkça atlandı. Mac süreleri NVIDIA ölçümü değildir.

```sh
# Kanıt kökünün verified/ dizininde. Mevcut ham dosyaları değiştirmez.
baseline=/home/ilkergalipatak/harpq-mistral.1EkKjY
pilot_py=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
PYTHONPATH=src "$pilot_py" scripts/audit_base_residency.py .. "$baseline"
```

Baştan tekrar: yeni bir kökte `src/` klonunda Mistral pilotundaki CUDA/io_uring
Release derlemesini yap. `scripts/run_mistral_pilot.py --full --mode stream` ile
aynı `--root "$baseline"` ve yeni kitaplığı kullan; `check-z` için `--budget zero`,
`check-d` için `--budget split512`, `check-s` için ek olarak `--selective-base`.
Sonra aynı yeni kökte `scripts/time_base_residency.py .. "$baseline"`, ardından
yukarıdaki audit. Zamanlama aracı var olan çıktılara yazmaz. Ayrı platform
kontrolü: `scripts/check_selective_base_cuda.py LIBRARY`.
