# Ayrılmış kalite adayını canlı Mistral hattına bağlama

[Ayrılmış kalite kapısı](MISTRAL_MLP_CONFIRM.md) geçtikten sonra, çekirdek
ve mevcut dört pack dosyası değişmeden, ilk gereksinimde katman/matris
prefix'ini seç. Bütün model veya W8 RAM'e/GPU'ya yüklenmez. Standart W6
zaten sığıyorsa gate/up/down W4/W6/W8; sığmıyorsa standart seçim korunur.
Ek W8 aşaması bulunmuyorsa çalışabilen standart W6'nın üzerine zorlanmaz.
Geriye kalan bütçeyle fazladan katman yükseltilmez. Bu yalnız doğrulanmış
paket ve base-only cache içindir. Aktif KV GPU'da kalır.

**Önce sabitlenen test:** ayrılmış panelin ilk penceresinin ilk 10 konumu.
İlki sekiz konumluk prefill; sonra GPU KV'ye eklenen birer gerçek korpus
tokenı. Üretilmiş on token değil, aynı geçmişte karşılaştırılabilir on
sonraki-token skoru. 2/4 GiB no-swap cgroup, 2560 MiB MPS sınırı,
1152 MiB GPU paket cache, sırasıyla 256/1280 MiB RAM paket cache,
mevcut satır embedding ve dilimli çıkış ağırlığı; üçünün ortak
hizalı okuma tavanı geçiş başına 4 GiB. Standart ve aday her bütçede
ayrı soğuk süreçlerde A/B ve B/A. Diske KV yazılmaz; varsayılan değişmez.

- Her geçişte 224 gerçek projeksiyonun kimliği ve talep ettiği aşama,
  GPU üzerinde 32 K/V çifti ve sıfır fallback; tüm 10×32.000 skor
  bağımsız yoğun referansa `atol=rtol=.002` ve her argmax aynı.
  Geniş bütçede hazır ayrılmış skorlar; darda ayrıca saf W4 referansı.
- 2 GiB'de iki yol da W4; 4 GiB'de ilk geçiş W4, sonraki iki adımda
  standart W6 ve aday matris dağılımı. Soğuk trafik eşit. Karşılaştırılabilir
  her sıcak aday adımında hizalı paket okuması **10.485.760 B** ve
  istek sayısı **1.536** azalmalı. Gerçek H2D'yi ayrıca say; SSD
  kazancını H2D kazancı sayma. Ek embedding/head ve süreç I/O'sunu ayır.
- Süreler senkronize host saatiyle tek ileri geçiş için; işlem süresi,
  kurulum ve serbest metin üretim hızıyla karıştırma. İki ters sıra
  sadece işlevsel pilot; daha hızlı model veya Q4_K_M üstünlüğü ilan etme.
