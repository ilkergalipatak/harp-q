# Dört RTX 4090’lı Windows makinesinde HARP-Q

Bu çalışma, tek RTX 4090 ile WSL2 altında paket okuma ve GPU hesabının
çalışabilirliğini sınar. [Mixtral 56-adım deneyi](MIXTRAL_LONG_DECODE.md)
ayrı bir deneydir; bu makinede eğitilmiş model çıktısı üretilmedi.

## Ortam ve deneyin kaynağı

- Windows NVIDIA sürücüsü 610.88; WSL2 Ubuntu 26.04, çekirdek
  `6.6.87.2-microsoft-standard-WSL2`; test dosya sistemi WSL ext4.
- Kaynak `7b486c2188fba43a2be3953a487d94541f85baea`. Mac’ten yalnız
  kaynak bundle’ı aktarıldı; SHA-256 doğrulandı. Model ağırlığı indirilmedi.
- Linux araçları geçici bir Ubuntu 24.04 konteynerinde: GCC/G++ 12.4.0,
  CUDA Toolkit 12.9.86, CMake 3.28.3, liburing 2.5. Release, SM 89,
  `HARPQ_ENABLE_CUDA=ON`, `HARPQ_ENABLE_IO_URING=ON`,
  `HARPQ_TRACE_PACK_SUBMITS=ON`. Testler konteyner dışında WSL'de çalıştırıldı.
- Docker'ın `--gpus device=...` seçimi tek başına PyTorch görünürlüğünü
  sınırlamadı. Ek olarak `CUDA_VISIBLE_DEVICES` fiziksel GPU 0'ın tam UUID'sine
  ayarlandı. İşlem yalnız bir CUDA aygıtı gördü ve aygıt UUID'si eşleşti.
  Diğer GPU'larda hesap çalıştırılmadı. Bu bir hız veya münhasır GPU kullanım testi değil.

## Sonuç

WSL'de Python 3.14.4 ve NumPy 2.3.5 ile **589/589** taşınabilir test
ve iki golden referans kontrolü geçti. Ext4 üzerinde **33/33** native test
geçti; atlanan test yok. Gerçek CUDA/IO kullanıldı; ağırlıklar test girdileriydi.

- İki streamed GEMV örneğinde W2, W4, W6, W8 ve sıfır-prefix kontrolü,
  bias var/yok durumları ve eksik residual'da geri dönüş geçti.
- GPU projeksiyonu için 48 cache'siz native/NumPy karşılaştırması ve dört
  bütçede 32 cache/rollback çağrısı geçti. Bu testler model uzman seçimi,
  uçtan uca token gecikmesi veya fiziksel NVMe bant genişliği ölçmez.
- İlk koşuda 12/33 test başarısızdı: varsayılan `/tmp` bu WSL'de tmpfs ve
  doğrudan I/O hizalama bilgisi bildirmedi. Aynı ikililerle, iki geçici dizin
  değişkeni ext4'e yönlendirilince 33/33 geçti. Buffered I/O'ya geçilmedi.

Mac'teki ham kanıt kopyası (Git dışında): `build/wsl4090-preflight-LPsJWC/`.
İlk ve son koşu korundu; yedi dosyanın aktarım özeti `evidence.sha256`
ile doğrulandı. Son koşunun `ctest-ext4.log` SHA-256 değeri
`2ddc2ea89da7799eb9b8332721ffd220f72fe0e8d37e61a0a6add96c8a114b60`.

## Tekrar çalıştırma

Bu makinedeki WSL hesabında çalışma dizini: `~/harpq-wsl-preflight.LPsJWC`.
Kaynak, sanal ortam, derlenen kitaplıklar ve ham günlükler burada duruyor.
Yeni oturumda GPU 0’ın **aynı fiziksel kart** olduğunu ve kullanılabilirliğini
kontrol et. Testi başlatmadan önce bu komutun bir satır vermesi gerekir:

```sh
nvidia-smi -i 0 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader
```

```sh
r="$HOME/harpq-wsl-preflight.LPsJWC"
cd "$r/src"
export PATH="$r/venv/bin:$PATH" LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export TMPDIR="$r/scratch-ext4" HARPQ_DIRECT_IO_TEST_DIR="$r/scratch-ext4"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
make test
make golden-check
ctest --test-dir "$r/build" -j1 --output-on-failure
```

## Gerçek Mixtral deneyi için gerekenler

Kontrol edilen WSL proje ve model konumları ile Windows kullanıcı önbelleklerinde
bu deneyin kaynakları bulunmadı. Eski Ubuntu’dan gerekenler: özgün ilk shard
(`model-00001-of-00019.safetensors`, 4.892.809.584 bayt), doğrulanmış
`demand-check/package` dizini ve mühürlü panelin `protocol.json` / `ids.npy`
dosyaları. Diğer 18 shard gerekmiyor.

## WSL çalıştırıcısı: dosyalar gelince

WSL ext4 üzerinde, **`~/harpq-wsl-preflight.LPsJWC/assets/` içine** ilk shard'ı
aynı adla, doğrulanmış paket dizinini `package/` olarak (sidecar'lar dahil)
ve iki panel dosyasını `inputs/` altında kopyala. Alternatif ext4 konumu için
`HARPQ_WSL_ASSETS` ayarlanabilir. Git deposuna veya `/mnt/c` altına koyma.

```sh
r="$HOME/harpq-wsl-preflight.LPsJWC"
cd "$r/horizon-runner"
gpu=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
bash scripts/mixtral_horizon_wsl.sh --plan "$gpu"   # yedi işçi, çevrimdışı
bash scripts/mixtral_horizon_wsl.sh --probe "$gpu"  # model gerekmez; gerçek GPU + paket izi
bash scripts/mixtral_horizon_wsl.sh --check "$gpu"  # aktarılan dosyaları ve GPU yolunu doğrula
bash scripts/mixtral_horizon_wsl.sh --run "$gpu"    # yeni bir kanıt dizininde 6+56 testi
```

`--run` ön kontrolü tekrarlar. Her işçiden önce iki Windows telemetri örneğinde
seçilen 4090 için kullanım %0, bellek ≤768 MiB ve Windows System (PID 4)
dışında süreç olmamalı. Kartın kullanım yüzdesi henüz sıfıra düşmediyse en çok 12 örnek alınır;
araya giren her dolu örnek önceki boş örneği iptal eder. Geçersiz telemetri,
yüksek bellek veya yabancı süreç için yeniden deneme yoktur. Aynı kullanıcının
ikinci HARP-Q koşusu aynı karta kilit alamaz; bu, diğer uygulamalara karşı
münhasır rezervasyon değildir. Her işçi CUDA sürücüsünün yalnızca seçilen
UUID'yi gördüğünü kontrol eder. Diğer kartlar deneye katılmaz.

Bu kalite koşusu `wsl2-4090-horizon-v1` olarak ayrı raporlanır: yalnız WSL'nin
sabitlenmiş iz kitaplığı, PyTorch 2.7.1+cu126 ve özgün girdi özetleri kabul
edilir. Kaynak BF16 shard'ı yalnız ilk işçiye verilir. W4, sürekli V/O W6
ve prefill W6 → decode W4 kolları aynı 448 decode konumunda değerlendirilir.
İki tekrar denetimi birebir eşleşmelidir; çalışma sonundaki SHA-256 bir
**kalite eşiğinin geçtiğini** değil, aynı ölçümlerin tekrar denetlendiğini
gösterir. Kalite kararı `audit.json` içindeki `fidelity` alanındadır.

**Ağırlıksız prova (2026-11-29).** WSL'ye kurulan kaynak `26cb6ca`;
Python 3.12 ortamında pilot kilidindeki 40 sürümün tamamı eşleşti. WSL'de
596 taşınabilir test geçti. `--probe` gerçek GPU 0'da W2/W4/W6/W8 çıktısını
NumPy ile karşılaştırdı; beklenen **10/10** doğrudan okuma, aygıt/inode,
ofset, boy ve sıra düzeyinde eşleşti. `--check` boş aktarım dizininde
eksik shard'ı bildirerek durdu. Makinedeki kayıtlar çalışma kökünde
`wsl-horizon-probe.json`, `wsl-runner-portable.log` ve `wsl-missing-assets.log`;
Mac kopyası `build/wsl-horizon-runner-26cb6ca/`. Bu bir Mixtral kalite
sonucu değildir. Dosya tesliminden sonraki paket bütünlük taraması da
çevrimdışı ön kontroldür; işçi içindeki talep üzerine okuma ölçümüne dahil edilmez.
