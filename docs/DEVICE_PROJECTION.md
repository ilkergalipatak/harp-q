# GPU'da kalan projeksiyon: sonuç ve tekrar üretim

2026-11-24. HARP-Q'nun senkron, batch=1 CUDA operatörü bir FP32 vektörü
GPU'dan alır, sıralı ağırlık paketleriyle çarpar ve çıktıyı çağıranın GPU
tamponuna yazar. Eski host API ve v2 biçimi değişmedi. Burada kanıtlanan birim
**projeksiyon**; tam Transformer değil.

## Gerçek TinyLlama-1.1B sonucu

B1 seed 20261103 paketleri ve ilk kayıtlı öğretmen girdisi, refit veya yeniden
paketleme yok. Her matris için bir oturumda sırayla prefix 1,2,3,4 (2,4,6,8 bit).
Kayıtlı RAM ve GPU streaming slotu **ayrı ayrı 256 KiB**. İki retention bütçesi:
(GPU,RAM)=(0,0) ve (512 KiB,512 KiB). Bias yok, batch=1; latency ölçümü,
ısınma veya model bağlam uzunluğu bu deneyde yok.

| Matris (katman 0) | Boyut (çıktı × girdi) | Kontrol | En büyük mutlak fark (NumPy) | 8-bit çağrıda SSD / ağırlık H2D |
|---|---:|---:|---:|---:|
| self_attn.q_proj | 2048 × 2048 | 8/8 | 5,36441803 × 10⁻⁷ | 4.718.592 / 4.457.728 bayt |
| mlp.down_proj | 2048 × 5632 | 8/8 | 2,98023224 × 10⁻⁸ | 12.320.768 / 12.256.512 bayt |

Eski native host yoluyla cihaz çıktıları bit düzeyinde eşit; bağımsız NumPy
karşılaştırması sabit atol=rtol=2e-4. Final 8-bit çağrılarında 16 chunk × 4
stage + giriş kontrolü: 65 × 4 = **260 bayt durum D2H**. Aktivasyon H2D/D2H
**0 bayt**; çalışma alanı **16.900 bayt** (çağıranın girdi/çıktısı ve ağırlık
cache'i hariç). Test düzeneği operatör *dışında* girdiyi yükler, sonucu
karşılaştırmak için okur. SSD baytı fiziksel tamamlanan hizalı okumadır; oturum
başındaki zorunlu pack SHA okuması ayrıdır. Bu erişim sırasında iki slotun
cache kazancı sağladığı iddia edilmez.

## Kabul kapıları ve kapsam

| Sözleşme kapısı | Doğrulama |
|---|---|
| 1. Prefix ve sayısal eşdeğerlik | 48 sentetik sıfır-retention çağrısı; iki matris, tail, değişen giriş/bias, host FP32 bitleri ve NumPy. |
| 2. Cache politikası | Dört G/R bütçesi, 32 çağrı; gerçek hit/eviction/dependency bypass, clear ve host/device geçişleri; eski yolun 26 sayaç alanıyla eşleşme. |
| 3. Gerçek matrisler | Yukarıdaki 16 koşul; ayrı denetim süreci ham çıktıları ve orijinal paketleri tekrar okur. |
| 4. Aktivasyon trafiği | Gerçek CUDA memcpy/async çağrılarını sınıflayan test ikilisi; 257→129→3 zincirinde ara tampon CPU'ya okunmadı. Fazladan satır D2H mutasyonu reddedildi. |
| 5. Sıralama ve sahiplik | İki nonblocking akış, gecikmeli üretici/seed/yayınlama, event ve stream hazır olma kontrolü; eksik seed beklemesi mutasyonu reddedildi. |
| 6. Hatalar | NaN/Inf girişinden sonra sağlam oturum; iki chunk sonrasında opsiyonel CRC hatasında bütün stage geri alındı. Yedi fatal koşulda beklenen hata, poisoned oturum, güvenli kapanış. |
| 7. Bellek ve regresyon | GPU ayırma/serbest bırakma, host register/unregister ve RAM dizi rezervasyonları bağımsız izlendi. Linux CUDA/io_uring kapısı; Mac yalnız CPU doğrulaması. |

Test sarmalayıcıları bu ikilinin kullandığı CUDA API'lerini kapsar; sistem geneli
PCIe profiler değildir. Çoklu GPU denenmedi. Arayüz tek cihaz, aynı sahip
thread/context ve contiguous FP32 içindir. Aktif KV burada SSD'ye taşınmaz.
Bu sonuçlardan token/s, TTFT, model kalitesi veya rakiplere üstünlük çıkarılamaz.

## Tekrar üretim

Ubuntu 24.04.4, RTX 4090 (sürücü 580.178.04), CUDA 12.0.140, sm_89,
G++12, ext4 /dev/nvme0n1p4; Python 3.12.3, NumPy 2.3.5. Ölçülen temiz
kaynak: `0c9913d2eb2c4dcd7891aa5979a62016561ac322`. Ubuntu çalışma kökü:
`/home/ilkergalipatak/harpq-dp7.6S2CdF`.

| Dosya | SHA-256 |
|---|---|
| source.bundle | 892d8e8f5923da6dc6e46911f4421906b7d22544d9a966964517f15965ed3e56 |
| evidence/summary.json | 729855e340c998667c03fc380eb2f603a8731d17017b3916b29ccf5a99de9b77 |
| Ölçülen probe | aae441a5e42e3ac2240406dbda4a0aac74ec0c2d71bf7ee908b8df096a9fc943 |
| CMakeCache.txt | 0e5c63d89d6a30cdd0983ce5c4beec273584aafd6bbd26f92faa896e880feb38 |

Özet, dört ham JSON çıktısının ve ilgili manifest/index/pack, öğretmen arşivi ve
kullanılan FP32 satırın kimliklerini içerir. Aşağıdaki komutlar mevcut Ubuntu
pilot ortamını kullanır; bir kurulum veya model indirmesi yapmaz.

```sh
cd /home/ilkergalipatak/harpq-dp7.6S2CdF/src
pilot_py=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
catalog=/home/ilkergalipatak/harpq-w4-baseline.jd5fYi/artifact-set.json
catalog_sha=ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034
probe=build/cuda/native/cuda/harpq_device_projection_probe
cmake -S . -B build/cuda -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$pilot_py"
cmake --build build/cuda -j4
ctest --test-dir build/cuda --output-on-failure
# Yeni koşu: hedef mevcutsa araç durur, üzerine yazmaz.
PYTHONPATH=src "$pilot_py" scripts/check_device_projection_real.py --artifacts "$catalog" \
  --artifact-sha256 "$catalog_sha" --probe "$probe" --cmake-cache build/cuda/CMakeCache.txt --output ../evidence-repeat
# Ölçülmüş orijinali denetle; GPU çıkarımı yapmaz.
echo '729855e340c998667c03fc380eb2f603a8731d17017b3916b29ccf5a99de9b77  ../evidence/summary.json' | sha256sum -c
PYTHONPATH=src "$pilot_py" scripts/check_device_projection_real.py --artifacts "$catalog" \
  --artifact-sha256 "$catalog_sha" --probe "$probe" --output ../evidence --audit
```

Mac'e yalnız özet/log/CMake kimlikleri kopyalandı; SHA, 16 benzersiz koşul ve
sabit tolerans doğrulandı (`build/dp7-audit.cMqBSt/`, Git dışı). Paketleri ve
sayısal çıktıları yeniden doğrulayan denetim Ubuntu'da yapıldı.

Son kaynakta Mac ve Ubuntu: 236 Python testi, smoke ve iki golden geçti.
Ubuntu CUDA + io_uring ON: 25/25 geçti, atlama yok. Ubuntu CPU + io_uring ON:
10 geçti / 15 CUDA koşulu atlandı. Mac CPU: 9 geçti / 16 platform koşulu atlandı.
Zaman değerleri çıkarım benchmarkı olarak kullanılmadı.
