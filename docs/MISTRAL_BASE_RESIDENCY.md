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
