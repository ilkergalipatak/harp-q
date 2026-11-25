# Mistral-7B: ağırlıkları ihtiyaç anında okuyan tam model pilotu

**25 Kasım 2026 — geçti.** 32 katmanın her projeksiyonu için gereken ağırlık aşamalarını
SSD'den RAM üzerinden GPU'ya getiren HARP-Q, aynı paketleri FP32'ye açan bağımsız
referansla iki bellek bütçesinde de aynı dört tokenı üretti. Girdi `The sky is`,
eklenen metin ` the limit for the`, yeni ID'ler `[272, 3607, 354, 272]`.
Her bütçede 224.000/224.000 sonlu logit tolerans içindeydi; en büyük mutlak
fark **1,62125e-5**. En küçük ilk–ikinci aday logit farkı yoğun yolda
0,0737276, paketli yolda 0,0737286.
Bu bir **uygulama doğruluğu** deneyi. BF16 checkpoint kalitesi, uzun bağlam,
MoE, enerji, başka motordan yüksek hız veya Q1 makale için yeterlilik ölçütü değil.

## Neler GPU'da kalıyor?

* 224 projeksiyon, tek oturumdaki native progressive GEMV yolunu kullanır;
  ölçülen modelde projeksiyonların yoğun ağırlıklarına geri dönüş yoktur. Ağırlık
  paketi `io_uring + O_DIRECT` ile okunur, tek 256 KiB kayıtlı RAM slotundan
  tek 256 KiB GPU slotuna geçer. 4-bit koşusunda base ve ilk residual istenir.
  Zorunlu slotlar, isteğe bağlı iki ağırlık önbelleğinin bütçesinden ayrıdır.
* 67 ortak FP32 ağırlık (embedding, normlar, lm_head) sürekli GPU'dadır:
  1.049.640.960 B. Aktivasyonlar ile KV, GPU'da hesaplanır; KV SSD'ye gitmez.
  Bir token başına KV artışı 262.144 B. Doğruluk koşusu logits'i karşılaştırmak
  için host'a kopyalar; ayrı zamanlama koşusu bunu yapmaz.
* Referans **ayrı süreçtir**: CPU'daki paketleri NumPy ile açar, en fazla bir
  projeksiyonun FP32 ağırlığını 224 MiB'lik tek GPU tamponuna yükler ve dense
  linear kullanır. Referansın ağırlık trafiği HARP-Q ölçümüne dahil değildir.

## Sabitler ve ilk kapı

* Ubuntu 24.04.4, RTX 4090 (sm_89), sürücü 580.178.04, nvcc 12.0.140,
  G++ 12; PyTorch 2.7.1+cu126, transformers 4.51.3, safetensors 0.5.3.
  Samsung 980 PRO 2TB, ext4. CUDA ve io_uring açık Release derlemesi.
* [Sabit model ve indirme envanteri](LARGE_MODEL_PILOT.md): revizyon
  `27d67f1b5f57dc0953326b2601d68371d40ea8da`; iki safetensors ve sekiz
  yan dosya, mantıksal toplam **14.485.815.439 B**. Anonim erişim. Shard
  hash'leri Ubuntu'da doğrulandı. Başka format/kontrol noktası indirilmedi.
* Group=128, 128×128 tile, dört adet 2-bit residual aşama. Hazırlamada
  224 gerçek matrisin her birinden ilk tile'ın kodları ve FP16 scale bitleri
  dört prefix için NumPy ile karşılaştırıldı. Tüm ağırlıkların NumPy ile
  tek tek kuantize edildiği iddia edilmiyor. Dört pack toplam 7.591.690.240 B;
  47.104 kayıt, index 22.953.893 B, manifest 52.156 B.
* İkinci shard'dan önce ilk shard'daki gerçek katman 0: 7 projeksiyon,
  dört prefix, seed=47104, sabit girdi ve önceden dolu iki KV konumu. Çıktı
  için en büyük mutlak hata 2,3842e-7; yeni K için 3,5763e-7, V için
  2,2352e-8. Her biri ayrı native ve yoğun süreçler arasında karşılaştırıldı.
* Tam model: eager attention, FP32 aktivasyonlar, TF32 kapalı, batch=1,
  deterministik greedy decode. Girdi `The sky is` (BOS dahil ID
  `[1,415,7212,349]`), dört prompt adımı ve üç decode adımı, yedi forward.
  Her süreç bir sonraki girdiyi kendi argmax'ından alır. Önceden belirlenmiş
  kabul: yedi × 32.000 logit sonlu, `atol=rtol=0.002`, dört token birebir.
  Her iki ağırlık bütçesi için aynı paketler ve girdi. Ayrı profilsiz zamanlama:
  warm-up=0, koşul başına bir üretim, kurulum ve açılış hash taraması hariç.

## RTX 4090'da tek koşuluk gecikme ve bellek

Saniye cinsinden; süre alma yalnız referans süreci sonlandıktan sonra,
her bütçe için taze ve sıralı bir süreçte yapıldı. TTFT dört prompt adımı
ve ilk üretilen ID'nin okunmasını içerir. ITL'ler sonraki üç token aralığıdır.

| GPU/RAM cache | Kurulum (TTFT dışı) | TTFT | ITL 1 / 2 / 3 | Süreç tepe RSS (KiB) |
|---|---:|---:|---|---:|
| 0/0 MiB | 28,075 | 17,828 | 4,429 / 4,441 / 4,444 | 1.762.504 |
| 8/32 MiB | 28,344 | 18,252 | 4,736 / 4,748 / 4,748 | 1.763.020 |

İki koşulda PyTorch peak allocated **1.087.047.168 B**, peak reserved
**1.088.421.888 B**. Bunlar tüm sürecin peak VRAM'i değildir; native tahsisler
ayrıca vardır. Aktif KV yedinci adımda 1.835.008 B. Native projeksiyonun
bildirdiği en büyük device workspace 115.204 B. Tek ölçümle p95 veya istatistiksel
hız farkı çıkarılmaz. Karşılaştırma için kullanılan yavaş yoğun referansın
627,37 saniyelik üretim süresi, motor hızı için baseline değildir.

## Neden küçük cache burada hızlanma vaat etmiyor?

Sıfır ve 8/32 MiB bütçelerindeki paketli koşuların yedi adımlık logits dizileri
bit düzeyinde aynıydı. Native sayaçlarda her adım **23.552** paket talebi,
**3.795.845.120 B** hizalı doğrudan okuma, **3.708.235.776 B** mantıksal
ağırlık H2D, **95.104 B** D2H doğrulama durumu; iki bütçede de **0 GPU /
0 RAM isabeti**. Hizalı/mantıksal oranı 1,024. Okuma baytı, uygulamanın
talep ettiği O_DIRECT extent'lerdir; sürücünün NAND sayacı değildir.
Nsight ile bağımsız uçtan uca transfer doğrulaması bu modelde yapılmadı.

Dense ve sabit prefix koşusunda her paket bir forward içinde yalnız bir kez
istenir. Bu yüzden o forward'da kurtarılabilecek okumalar, **başlangıcında**
cache'de kalan paketlerle sınırlıdır. Gerçek manifestte base başına
9.728 × 143.360 B, 1.024 × 229.376 B ve 1.024 × 262.144 B hizalı extent var;
ilk residual aynı geometriye sahip. Her slot 256 KiB ücretlendirildiğinde
32 GPU + 128 RAM slotunu birbirinden farklı en büyük base paketlerine ayırmak
en fazla **41.943.040 B (%1,105)** doğrudan okuma ve 32 GPU isabetiyle en
fazla **8.356.480 B (%0,225)** ağırlık H2D tasarrufu sağlayabilir. Bunlar
ısınmış cache için analitik üst sınırlardır; ölçülen tasarruf sıfırdır.
Bu geometride %10 okuma azalması hedeflenecekse, 40 MiB toplam saklama
bütçesiyle yalnız eviction kuralını değiştirmek yeterli değildir.

Bir sonraki karşılaştırma için öneri: aynı checkpoint/shard'larla, küçük cache'i
negatif kontrol olarak tut; sıfır-cache, mevcut eviction ve tokenlar arasında
seçilmiş base paketlerini koruyan politikayı **aynı** daha büyük toplam bütçede
karşılaştır. Örneğin 512 MiB toplam saklama hâlâ bir 4-bit geçişin yalnız küçük
bir bölümüdür. Önce aynı prefix'te token/logits eşitliği ve gerçek okuma/H2D
azalması aransın. Bunlar sağlanırsa ayrı tekrarlı süre dağılımı ölçülsün.
Bu öneri sonradan [eşit bütçeli 512 MiB deneyinde](MISTRAL_BASE_RESIDENCY.md) sınandı.
Daha az bayt her zaman daha düşük gecikme değildir.

## Tekrar ve kanıt

Ubuntu kanıt kökü: `/home/ilkergalipatak/harpq-mistral.1EkKjY`.
Çıktılar ve ağırlıklar Git dışında. Test edilen kaynak `893f16a`; temiz bir
klondaki değişen pilot dosyaları deney kopyasıyla bayt bayt karşılaştırıldı.
İki ayrı denetimde üretilen nihai JSON dosyaları (`model-pass.json` ve
`verified-full.json`) aynı SHA-256'ya sahip:
`22fbc8ec732c97b67905285d3f49a880d86fd6aaf4d2a3b399a80db86f7e088d`.
Koşu sonunda deney kökü `du -sb` ile 31.049.265.584 B; bu son anlık ölçüm,
deney boyunca disk yüksek su işareti değildir.
Hazırlık makbuzunun SHA-256'sı
`3d0a3ec185d3794c723a30aa74b24adea90569635cc42e571431a5b68699b752`;
manifest `d59137a9f2fd10fc6998da109501c6245beefc5724f29972910b989615a1acae`;
native kitaplık `b6594875496ff3fb8add9a9b23b38dcd1f080580f048bcedebd05613af94e6b4`.
İki paketli koşudaki logits dosyası:
`34d9266b865f0f2c1fe94b7275f02bf89ef052d4121f4a580e9153bd1793d611`;
bağımsız yoğun referans:
`1be855967387f9c7db62c23afa856c776bf700cfda4da6667996f6915f5b952b`.
Host profili `src/build/profile.json`:
`0ca9d546113a797051b92c47ef7b720aec7c9112efb921a9a729b4fe7c26f751`.
Mac ve Ubuntu: 249/249 Python testi, smoke ve iki golden geçti. Ubuntu
CUDA/io_uring: 25/25 native test. Mac CPU-only: 9 geçti, 16 platform testi
açıkça atlandı; Mac'te GPU performansı ölçülmedi.

Kaydedilmiş üretimleri, GPU'ya yeniden yüklemeden, kökün `verified/` dizininden
bağımsız denetlemek için:

```sh
pilot_py=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
PYTHONPATH=src "$pilot_py" scripts/audit_mistral_pilot.py ..
PYTHONPATH=src "$pilot_py" scripts/audit_mistral_pilot.py .. --full
```

Yeni bir kökte üretimi tekrarlamak için aşağıdaki komutları kaynak dizininde
çalıştır. `assets/` yalnız sabit revizyonun belirtilen dosyalarını içerir.
İlk kapıya kadar ikinci shard gerekli değildir. Her çıktı dizini **yeni**
olmalıdır; makbuz ve ham logits kanıtı üzerine yazılmaz.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
    -DPython3_EXECUTABLE="$pilot_py"
cmake --build build/cuda --parallel
ctest --test-dir build/cuda --output-on-failure
lib=build/cuda/native/cuda/libharpq_torch_projection.so
pilot_root=/path/to/new/pilot
run() { "$pilot_py" scripts/run_mistral_pilot.py --root "$pilot_root" --library "$lib" "$@"; }
"$pilot_py" scripts/check_mistral_encoder.py "$lib"
"$pilot_py" scripts/prepare_mistral_pilot.py "$pilot_root" "$lib"
run --mode reference --output "$pilot_root/block-ref"
run --mode stream --output "$pilot_root/block-native"
"$pilot_py" scripts/audit_mistral_pilot.py "$pilot_root" --output "$pilot_root/layer0-pass.json"
"$pilot_py" scripts/prepare_mistral_pilot.py "$pilot_root" "$lib" --full
run --full --mode reference --output "$pilot_root/model-ref"
for b in zero bounded; do
    run --full --mode stream --budget "$b" --output "$pilot_root/model-$b"
    run --full --mode stream --budget "$b" --traffic --output "$pilot_root/timing-$b"
done
"$pilot_py" scripts/audit_mistral_pilot.py "$pilot_root" --full --output "$pilot_root/model-pass.json"
```
