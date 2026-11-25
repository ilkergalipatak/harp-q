# Mistral-7B: eşit SHA uygulamasıyla gerçek açılış kontrolü

Önceki [iki kollu deney](LAZY_OPEN_GATE.md), isteğe bağlı doğrulamanın
ilk tokenı erkene aldığını fakat sıcak tokenı yavaşlattığını gösterdi.
Tam taramanın SHA uygulaması farklıydı. Bu deney iki etkiyi ayırır:

- **Portable:** önceki ölçümde kullanılan kütüphane, bütün v2 pack'lerde
  PicoSHA2; doğrulamama veya cache'ten önceki sonucu kullanma yok.
- **Fast:** aynı 64 KiB tampon, aynı dosya, ofset ve tam içerik kontrolü;
  yalnız v2 pack taraması OpenSSL EVP kullanır. V1 ve indeks kontrolleri değişmez.
- **Demand:** fast ile aynı CUDA kütüphanesi. Güvenilen tablo sonunda değil,
  açılışta kontrol edilir; payload her gerçek SSD okumasında GPU öncesi
  doğrulanır. Eksik zorunlu paket yine açılışı engeller.

**Birincil protokol:** 2, sonra 4 GiB no-swap cgroup; tek RTX 4090'da
2.560 MiB MPS tavanı; ayrı süreç ve doğrulanmış soğuk özel dosyalar.
Aynı on altı giriş (8+8), dört greedy çıktı. Sıra her bütçede
portable/fast/demand ve tersidir. Aynı-budget logits ve aktarım planı
değişmemeli. Açılış, ilk token, gerçek dört tokenın her birine ulaşma
süresi ve devam tokenları ayrı raporlanır. Fast eksi demand farkı **tüm
doğrulama politikasının** etkisidir; saf SSD servis süresi değildir.
Kısa protokol için dört gözlenen noktadan ilerisi tahmin edilmeyecek.

**İkincil uzun istek protokolü (uzun koşular başlamadan sabitlendi):** yeni
model/istem seçmeden aynı 2 GiB zarfında fast/demand/demand/fast. Her
üretim ilk EOS'ta veya 32 yeni tokenda durur. EOS gelirse başka prompta
geçilmez. İlk token, son token, her gerçek tokenın kümülatif süresi ve
iki yöntem arasındaki ilk sıra değişikliğinin token konumu raporlanır.
Tüm yol için prefix, aligned SSD, H2D ve GPU KV geometrisini kontrol et;
bayt düzeyinde aynı native logits ve KV paylaşmayan bağımsız yoğun
kuantize yürütmeyle karşılaştır. Tamamlanmayan koşu ölçüm olarak
kullanılmaz. Bu bir uzunluk kontrolüdür, yeni bir dil kalitesi,
çok-kullanıcılı throughput veya iki farklı GPU sonucu değildir.

## Sonuç: ilk yanıt ve tamamlanma süresi aynı hedef değil

Ubuntu 24.04.4, Ryzen 9 7950X, RTX 4090, sürücü 580.178.04, toolkit
12.0.140, Torch 2.7.1+cu126, Samsung 980 PRO/ext4. Isınma yok. Tüm
ölçümlerde batch 1, 256 MiB GPU cache; dar/geniş zarfta 256/1.280 MiB
kompakt RAM cache. Özel MPS tahsis sınırı gerçek CUDA tahsisiyle sınandı.
Soğuk kaynak dosyaları aynı, toplam süreç belleği ile ağırlık cache'i farklı
kavramlardır. 12/12 kısa koşu geçerli; OOM yok. A/B ayrı süreçlerdir.
Bu, fiziksel olarak 24 GB'lık kartın tamamına erişen en hızlı Mistral
referansı değildir: istemciye verilen 2.560 MiB'te tek seferde yerleşmeyen
projeksiyon ağırlıklarını nasıl çalıştırdığımızı karşılaştırır.

| RAM | Açılış | İlk token A/B (s) | Decode medyanı A/B (s/token) | Dördüncü token hazır A/B (s) |
|---|---|---:|---:|---:|
| 2 GiB | Portable | 41,505 / 40,821 | 2,935 / 2,930 | 50,308 / 49,609 |
| 2 GiB | Fast | 16,123 / 16,128 | 2,933 / 2,933 | 24,919 / 24,928 |
| 2 GiB | Demand | 13,192 / 13,178 | 4,189 / 4,182 | 25,760 / 25,721 |
| 4 GiB | Portable | 42,318 / 42,344 | 4,110 / 4,121 | 54,650 / 54,715 |
| 4 GiB | Fast | 17,659 / 17,674 | 4,111 / 4,108 | 29,991 / 29,994 |
| 4 GiB | Demand | 15,179 / 15,208 | 5,646 / 5,668 | 32,109 / 32,208 |

İlk ve dördüncü token sütunları süreç başlatmadan o tokenın hazır olmasına
kadar doğrudan ölçüldü. Decode medyanı üç gerçek aralıktan hesaplandı.
Portable → fast, **aynı pack'leri okumaya devam ederek** ilk tokendan
24,66–25,38 s kazandırdı. Fast → demand ilave 2,47–2,95 s kazandırdı.
Eşleşmiş koşularda portable→demand ilk-token farkının yaklaşık %89–91'i
yalnızca tam tarayıcıyı hızlandırarak elde edildi. Bu oran genel bir
SSD/CPU maliyet ayrıştırması değildir.

Her iki tekrarda fast, 2 GiB'de dördüncü tokenda, 4 GiB'de üçüncü
tokenda demand'i yakalayıp geçti. Dar/geniş zarfta fast oturum kurulumu
6,02 / 5,75 s dolayında; demand 0,47–0,49 s. Buna karşılık hazırdan ilk
tokene iki prompt grubu demand'de 9,90 / 11,91 s, fast'ta 7,21 / 9,03 s.
Talep üzerine doğrulamanın maliyeti ilk ileri geçişte de ortaya çıkıyor.
Fast sıcak decode süreleri portable ile benzer: iki kol pack'leri açılışta
doğrular, fakat **ikisi de** üretirken gereken ağırlıkları parçalı yükler.
Bunlar modeli tümüyle GPU'ya alan kontroller değildir.

**Bayt ve doğruluk kanıtı.** Fast açılış izinde bütün dolu pack'ler
115.840 sıralı pread ile toplam 7.591.690.240 B okunmuş, hiçbir atlama
veya örtüşme yok. Demand açılış izinde 0 B pack payload; ilk W4 parçası
için iki adet 262.144 B fiziksel okuma. Oturum kurucusunda işletim
sisteminin blok sayacı fast/portable için 7.614.697.472 B, demand için
24.518.656 B. Model hazır olana veya dört token bitene kadar yapılan
toplam I/O ile karıştırma. Geçiş başına SSD/H2D, cache ve W4/W6 seçimleri
üç kolda da bağımsız planla eşleşti. Bütçe başına logits dosyaları aynı,
19 × 32.000 skor yoğun referansla tolerans içinde ve bütün argmax'lar
aynı (azami mutlak fark 0,00002480 / 0,00003147). Özgün FP32'ye eşit
kalite veya GGUF'a üstünlük iddiası yok.

Dört tokenlık gerçek üretimin **beş ileri geçişinde**, açılış hariç,
dar bütçede her yöntem 16.815.718.400 B hizalı SSD / 16.398.556.704 B
mantıksal paket / 17.471.549.440 B ağırlık H2D taşıdı. Geniş bütçede
bunlar 19.987.906.560 / 19.521.181.104 / 24.888.020.992 B.
Hizalı/mantıksal oranı 1,0254 ve 1,0239; bu yalnız gerçekleşen paket
okumalarının dolgu maliyetidir. Başlangıç taraması, yeniden okumanın
toplam maliyeti, KV, NAND veya DRAM trafiği bu oranla ölçülmez.
Fazladan RAM, bu politikada daha yüksek hassasiyet seçimine harcanır.

Birincil ham denetim SHA-256: `43118dbf510aa8d915225bf0e0c6b81d34e02f653c4fba1c51cd312354a49e70`.
Fast/demand kütüphanesi: `aa1d5f50e2c148dc0359bda3821875a3ef99491d28efbd0a5351b4b0242d7930`.
Portable için önceki ölçümün `46d5e831…` kütüphanesi kullanıldı; zamanı
eski rapordan taşınmadı, bu seride yeniden ölçüldü.

**Sonraki sistem kapısı.** Kullanılmayan residual'ları açılışta okumayan
demand yolunu koru. Aynı dört yuvaya tamamlanmış READV grubunda, bağımsız
paketlerin SHA/CRC işini çağıran iş parçacığı ve en fazla bir kalıcı
yardımcı arasında paylaştırmayı ayrı sınayabiliriz. Önce tek doğrulayıcı
ile grup süresini ölç. Çok küçük ve tekli okumaları seri bırak. Bütün
grup doğrulanmadan tek bir paket yayımlama; kısa okuma, ikinci dilimde
bozuk padding, eksik residual, istisna/kapanış sırasında worker ömrü
ve hatadan sonra cache görünürlüğü için test gereklidir. Aynı pin,
logits, hizalı SSD, H2D ve 1 MiB pinned tavanı altında iki ters sıralı
çiftte sıcak token medyanı en az %5 iyileşmeden yeni yolu seçme.
Başka bir GPU veya eğitilmiş MoE modelindeki hız bu deneyden çıkarılamaz.

## 2 GiB: 32 tokenlık gerçek istek

Her tekrar ilk EOS'a veya 32 çıktı tokenına kadar bağımsız ilerledi;
dört süreçte de EOS gelmeden 32 çıktı tamamlandı. Başlatmadan son tokene
kadar süre medyan token hızından tahmin edilmedi.

| Yöntem | İlk token A/B (s) | Sonraki 31 aralığın medyanı A/B (s/token) | İstek tamamlanması A/B (s) |
|---|---:|---:|---:|
| Fast | 16,210 / 16,190 | 2,940 / 2,938 | 107,353 / 107,297 |
| Demand | 13,219 / 13,227 | 4,180 / 4,186 | 142,779 / 142,959 |

Talep üzerine açılış yaklaşık üç saniye önce çıktı vermeye başladı.
Tam tarama iki tekrarda da **4. tokenda** öne geçti, isteği yaklaşık
35,4–35,7 s önce bitirdi. Bu tek istem için ölçülen geçiş noktası
genel bir otomatik seçim eşiği değildir. Dört süreç de
107.954.831.360 B hizalı ağırlık okudu (açılış hariç, iki prompt grubu
ve 31 decode ileri geçişi). Son KV: 47 konum, 12.320.768 B, GPU'da.
Tam nedensel yoğun kuantize referans aynı 47 konumu kendi hesabından
üretti; dört koşunun logits dosyaları bayt bayt aynı, 47/47 argmax ve
32/32 üretilen token eşleşti. 47 × 32.000 skorda en büyük mutlak fark
0,00020934'ten küçüktü. Dört süreçte OOM yok. Uzun rapor
`d985f3e16d0f86d3510290cb4562d580ac07466f03c9ec79d14daca999a0dc08`,
yoğun referans raporu
`201d3d32b53865b2f7f97cf0c334541c4cfd2d072f809a9c2cf726a2ac796824`.
Kısa deneyin aynı ham kayıtlara trafik toplamı ekleyen güncel raporu
`3c4636a2fd1b6b1da81059beae6240f0c09bbab678c5e46c1ce3d46e6d8162a8`.

## Çevrimdışı tekrar

`TRACE=/home/ilkergalipatak/harpq-fastscan.ITiJdE`,
`B=/home/ilkergalipatak/harpq-budget.Q3WGPJ` özel fixture ve ham koşular;
`Q=/home/ilkergalipatak/harpq-upper-test.IIZMMv` doğrulanmış veri ve dört
tokenlık yoğun referans. Bu dizinler mevcut kanıttır; yeniden **zamanlama**
için [önceki hazırlık tarifine](LAZY_OPEN_GATE.md) göre yeni bir 0700
`harpq-budget.XXXXXX` kopyası ve yeni iz dizini oluştur. Model sayfaları
yalnız bu özel kopyada soğutulur. Sistemin page cache'ini boşaltma.

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
IDS="$Q/inputs/ids.npy"
LIB="$TRACE/src/build/f/native/cuda/libharpq_torch_projection.so"
PORT=/home/ilkergalipatak/harpq-demand.1x5jS4/src/build/d/native/cuda/libharpq_torch_projection.so
REF=/home/ilkergalipatak/harpq-native-extent.psIVkZ/src/build/e/native/cuda/libharpq_torch_projection.so
PROBE="$TRACE/src/build/f/native/harpq_chunked_container_probe"
PIN=5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430
# LIB: Release, HARPQ_ENABLE_CUDA=ON, HARPQ_ENABLE_IO_URING=ON, SM89,
# GCC/G++12, HARPQ_SCALE_TABLE=ON ve HARPQ_FAST_EAGER_SHA=ON. Diğer ayarlar önceki gibi.
"$PROBE" --pack-hash  # openssl
for p in 0 2; do
  strace -qq -yy -s 0 -e trace=pread64,read,readv,preadv,preadv2,mmap,io_uring_enter \
    -o "$TRACE/sample-$p.strace" "$PROBE" "$B/fixtures/full/weights" --sample "$PIN" "$p"
done
strace -qq -yy -s 0 -e trace=pread64,read,readv,preadv,preadv2,mmap,io_uring_enter \
  -o "$TRACE/eager.strace" "$PROBE" "$B/fixtures/full/weights" --sample - 0
PYTHON="$PY" bash scripts/demand_envelope_times.sh "$B" "$IDS" "$LIB" "$PORT"
match=(--root "$B" --traces "$TRACE" --library "$LIB" --portable-library "$PORT" --ids "$IDS" --oracle "$Q/greedy")
"$PY" scripts/audit_demand_envelope.py "${match[@]}" --out "$TRACE/new-short.json"
PYTHON="$PY" bash scripts/demand_envelope_times.sh --long "$B" "$IDS" "$LIB"
"$PY" scripts/replay_repaired_envelope.py opening32 --root "$B" --ids "$IDS" --library "$REF" --out "$TRACE/new-oracle"
"$PY" scripts/audit_demand_envelope.py "${match[@]}" --long-oracle "$TRACE/new-oracle" --out "$TRACE/new-long.json"
```

Kendi metninden iki açılış yolunu denemek için:

```bash
gen=("$PY" scripts/generate_packed.py --model mistral-repaired --assets "$B/fixtures"
     --library "$LIB" --cache-mib 256 256 --compact-ram --extent-reads
     --aligned-read-budget-bytes 4294967296 --eligible-prefixes 2 3 --max-new-tokens 4)
"${gen[@]}" --prompt "Türkiye'nin başkenti"
"${gen[@]}" --trusted-demand-sha256 "$PIN" --prompt "Türkiye'nin başkenti"
```

Bu CLI örneğinde paket cache boyutları ayarlıdır; harici systemd/MPS
tavanları yoktur, dolayısıyla bu iki komut gecikme kanıtı değildir.
İlk komut seçilen kütüphanenin tam taraması ile açar; `LIB` burada
OpenSSL'li derlemedir. İkinci komut tam tarama yapmaz. Her ikisi aynı
doğrulanmış kalibre edilmiş makbuzu ister; standart Mistral paketi bu
açık model seçimine sessizce ikame edilmez.

Ubuntu'da bu iki normal CLI komutu 12 tokenlık aynı girdi için aynı
dört tokenı verdi: `[1094, 28729, 2923, 28742]`, metin olarak `Ankara'`.
Beş ileri geçişte de W4 seçildi; iki yolun kayıtlı okuma adımları ve
trafik sayaçları eşleşti. Bu bir işlev testi, genel Türkçe kalite ölçümü değil.
Mac ve Ubuntu'da 379 Python testi geçti. Native pakette Ubuntu'da 31/31
test geçti; Mac'te 12 test geçti, platforma özgü 19 test açıkça atlandı.

İki yolun sağlam kaynakta aynı çıktıyı vermesi, hata sözleşmelerini
özdeş yapmaz: fast hiç istenmeyecek bozuk bir residual'ı açılışta
reddeder, sonraki okumada dosya kimliği ve mantıksal CRC'yi denetler.
Demand kullanılmayan içeriğin denetimini erteler, **her tekrar okumada**
fiziksel padding dahil SHA'yı denetler. Otomatik kip değiştirilmedi.
