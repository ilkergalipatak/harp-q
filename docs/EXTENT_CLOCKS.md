# Mistral-7B: birleşik okumada bir tokenın süresi

Bu deney [birleşik paket okuması](NATIVE_EXTENTS.md) açıkken kalan gecikmeyi
ölçer. Yeni kuantizer, yeni kalite puanı veya hızlanma iddiası değildir.
Referans: Mistral-7B-v0.1, HARP-Q W6, batch 1, 16 sabit girdi (8+8
prefill), dört greedy token. Her soğuk süreç ayrı 4 GiB cgroup, swap=0
ve 2.560 MiB CUDA istemci tavanındadır. GPU/RAM ağırlık cache'i
256/1.280 MiB; KV GPU'da. Isınma yok; çıktı tokenları arasındaki üç
aralığa “sıcak” denir. Ubuntu 24.04, Ryzen 7950X, RTX 4090, sürücü
580.178.04, CUDA toolkit 12.0, Torch 2.7.1+cu126, Samsung 980 PRO/ext4.

## Ölçümün sınırı

Önceki host saatinde `ssd_submit_wait` saf SSD süresi değildi.
Yalnız tanılama derlemesinde (`HARPQ_ENABLE_CACHE_DIAGNOSTICS=ON`),
artık her READV grubu için üç zaman damgası var. Bunlar iki aralığı ayırır:

- **Direct READV çağrısı:** tampon/ofset doğrulaması, iovec hazırlığı,
  liburing gönderimi ve tamamlanmayı host'ta bekleme. NVMe aygıtının
  iç servis süresi veya kuramsal bant genişliği değildir.
- **CRC ve bayt muhasebesi:** çağrıdan dönen içeriğin paket başına CRC32C'si
  ve fiziksel/mantıksal bayt döngüsü; ayrı codec doğrulaması burada değildir.

İki aralık, aynı projeksiyonun üst sayacından çıkarılır. Kalan bölüm yuva
alma/yayımlama, varsa tekli okuma ve diğer yükleme işlemleridir. Her token
için ayrık sürelerin toplamı, GPU'dan greedy tokenın alındığı iki uç nokta
arasındaki duvar saatine tam eşit olmalı. “Hesap ve sonluluk bekleme”,
stream bağımlılıklarını da içerir; GPU kernel süresi olarak yorumlanamaz.
İki prompt grubunun ayrı token uç noktaları yoktur; birlikte raporlanırlar.

## RTX 4090 sonucu

| Temiz süreç sırası | Başlatmadan ilk tokene (s) | Üç sıcak aralığın medyanı (s/token) |
|---|---:|---:|
| C, sayaç açık | 42,917 | 4,1264 |
| C, sayaç kapalı | 42,902 | 4,1175 |
| D, sayaç kapalı | 42,994 | 4,1325 |
| D, sayaç açık | 43,163 | 4,1286 |

Tanılama farkı C: **+%0,22**, D: **−%0,10**. Bunlar araç maliyetinin
genel bir tahmini değil. A ve B ön çiftleri doğruluktan geçse de son
kontrol tokenları sırasıyla CMake hazırlığı ve ilk profil başlatımıyla
çakıştı; iki çiftin de süreleri bu özete dahil değil.

| Sıcak tokenın ayrık bölümleri (iki tanılama × üç aralık) | Ortalama (ms/token) | Toplam sürede pay |
|---|---:|---:|
| GPU hesabı, bağımlılık ve sonluluk sonucunu bekleme | 1.286,75 | %31,19 |
| Doğrudan READV çağrısı | 1.255,98 | %30,45 |
| Host paket/codec doğrulaması (RAM isabetlerindeki CRC dahil) | 1.080,79 | %26,20 |
| Birleşik SSD grubunun CRC ve bayt muhasebesi | 284,39 | %6,89 |
| Geri kalan tüm işlemler, native dışında geçen süre dahil | 217,45 | %5,27 |
| **Toplam** | **4.125,36** | **%100** |

Her sıcak adımda **6.328 grup**, 4.048.015.360 B blok okuması ve
5.294.946.304 B ağırlık H2D. Sekiz sınırlı koşu ve bağımsız cihaz
koşusunun tümü aynı W6 referansıyla bit düzeyinde aynı 19×32.000 FP32
skoru ve aynı dört greedy ID'yi (`[13,13,13,13]`) verdi. 19 konumun
aktif KV'si GPU'da 4.980.736 B. Bu tek girdi dil kalitesi testi değil.

**Bağımsız CUDA izi.** Normal kitaplık, ayrı ve toplam bellek tavanı olmayan
süreç, yalnız ilk sıcak forward. CUPTI aynı süreç/bağlamda 34.304 ağırlık
H2D'sini (261,75 ms), 35.328 GEMV'yi (395,79 ms), 35.552 sonluluk
kernelini (59,69 ms), 35.552 dört baytlık D2H durum aktarımını (28,90 ms)
ve 36.224 cihaz içi kopyayı (60,42 ms) gördü. İzlenen faaliyetlerin
birleşimi **835,91 ms / 4.146,58 ms**; bu oran SM kullanım yüzdesi değil.
İlk eksik profil, işçi iki seçenek birlikteyken kitaplık kimliğini iki
kez raporlamaya çalıştığından geçersizdi. Kimlik bir kez yazılacak şekilde
düzeltildi, dört seçenek birleşimi test edildi ve yeni süreçteki tam iz
doğrulandı. Eski izden veri tamamlanmadı.

**Sıradaki deney:** SSD okuması tek başına baskın değil. Yeni bir kuantizer
veya daha büyük bir cache yerine, paket başına çıkan GPU sonucunu aday
tampona yazma ve sonluluk kontrolünü tek işlemde birleştiren isteğe bağlı
bir yolu sınamak. Hipotez, küçük ayrı cihaz kopyaları ve gönderim masrafının
azalmasıdır; henüz ölçülmüş kazanç değildir. Aynı token geçmişi, skorlar,
SSD/H2D ve 4 B durum kontrolü korunmalı; taşma, bozuk residual ve kaynak
hatası durumlarında hiçbir kısmi çıktı yayımlanmamalı. Aynı bellek
tavanlarında iki ters sıralı çiftin her birinde sıcak medyan en az %5
iyileşmezse varsayılan yol değişmemeli.

## Tekrar ve denetim

Ubuntu deney kökü `E=/home/ilkergalipatak/harpq-extent-phases.38wWSb`,
modeller/logitler Git dışında. CMake Release, GCC/G++12, SM89, CUDA ve
io_uring açık, scale tablosu açık. Normal ve tanılama ayrı build dizinlerinde.
Kayıt için [soğuk dosya ve geçici servis komutu](CONSTRAINED_W6.md) ile
`--host-gib 4 --arm harp --cache-ram-mib 1280 --compact-ram --sources extent`
kullanılır; yalnız tanılamada `--phases` eklenir. Çıktılar yeni olmalı;
kurulum, derleme, ctest ve bağımsız profilin **tamamı**, zamanlanan dört
servis başlamadan önce bitmeli veya son servis kapandıktan sonra başlamalı.
Sınırlandırılmamış cihaz izi için [profil komutuna](MISTRAL_DECODE_PHASES.md)
`--extent-sources` eklenir; profil süreleri cgroup süreleriyle toplanmaz.

Ham dosyaların bulunduğu dizinlerde aşağıdaki komut ölçüm yapmadan kayıtları
yeniden denetler. `extentClock{OffA,OnA,OnB,OffB}` ön çalışmalardır.
Temiz zamanlama sırası `extentClockOnC`, `extentClockOffC`,
`extentClockOffD`, `extentClockOnD` şeklindedir. CUDA profilini başlatmadan
önce son servisin yalnız token metnini değil **başarılı çıkışını** bekle.
Eski ve yeniden derlenen tanılamasız kitaplık farklı binary hash'lerine
sahiptir; temiz çiftlerde hep yeniden derlenen kitaplık kullanılır.

```sh
cd "$E/src"
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
B=/home/ilkergalipatak/harpq-budget.Vff0L5
OLD=/home/ilkergalipatak/harpq-native-extent.psIVkZ
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA/protocol/ids.npy
C=/home/ilkergalipatak/harpq-compact.SwNGQu/clean-audit.json
LIB=native/cuda/libharpq_torch_projection.so
PYTHONPATH=src "$PY" scripts/audit_extent_clocks.py \
  --root "$B" --ids "$Q" --prior "$C" --extent-reference "$OLD/clean-pairs.json" \
  --normal "$OLD/measured.so" --release "$E/src/build/release/$LIB" \
  --diag "$E/src/build/diag/$LIB" --device "$E/device-complete" --output "$E/replay-new.json"
```

Native kaynak `438f132`, deney ve denetim kodu `197c53a`.
Rapor SHA-256: `37cb5445266ea2f3060bec33c81935b655af1e3f3df521524f0e19a1f6f11d12`.
Mac ve Ubuntu'da 341 Python testi, smoke ve iki golden geçti. Ubuntu'da
hem normal hem tanılama yapılandırmasında 31/31 native test geçti.
Mac'te 12 native CPU testi geçti; diğer 19'u platform gerekçesiyle atlandı.
