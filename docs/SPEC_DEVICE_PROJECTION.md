# Spec: GPU'da kalan projeksiyon giriş/çıkışı

Modül: **`device-projection`**, onaylı `CAPABILITY_MAP_STREAMED_MODEL.md` içindeki ilk modül.
Tarih: 2026-11-03; durum güncellemesi:2026-11-24. **DP0–DP8 tamam.** RTX4090
kanıtları, kabul kapıları ve yeniden üretim: [DEVICE_PROJECTION.md](DEVICE_PROJECTION.md).
Kullanıcının “onaylıyorum” yanıtı bu sözleşmeyi onayladı. DP0–DP8 uygulama planı ve görevleri
2026-11-04 tarihinde ayrıca onaylandı; durum `tasks/plan.md` ile `tasks/todo.md` içindedir. Sözleşme onayı,
henüz yapılmamış CUDA testinin geçtiği veya tam-model entegrasyonunun tamamlandığı anlamına gelmez.

## Amaç, varsayımlar ve tüketici

Mevcut `CachedChunkSession` ağırlık yükleme/cache yoluna, bir projeksiyonun girdisini GPU'dan
alıp çıktısını GPU'da bırakan dar bir C++ sınırı eklemek. SSD→registered RAM→GPU ağırlık yolu
korunur. Bu, sonraki `streamed-tinyllama` modülünün tükettiği operatördür; tam model değildir.

Varsayımlar: tek CUDA cihazı/owner thread, inference-only, çağrı başına bir vektör (batch1 GEMV),
contiguous FP32 giriş/opsiyonel bias/çıkış, mevcut signed-int2/FP16-scale v2 ağırlıkları,
prefix1–4. FP16 tensor dönüşümü, prefill için çoklu satır yürütme ve PyTorch bağlayıcısı
tüketici modülde GPU üzerinde ele alınacak. Yeni GEMM veya tensor-core optimizasyonu yok.

Başarı, “tensora device etiketi koymak” değil; operatör içinde aktivasyon H2D ve D2H
payload trafiğinin sıfır olduğunu, çıktının hazır kaldığını, cache/prefix davranışının ve
hesap sonucunun korunduğunu RTX4090'da bağımsız kontrollerle göstermektir.

## Mevcut davranış ve geriye uyumluluk

`native/src/cached_chunk_session.cpp` içindeki `Run` host girdisini H2D, çıktıyı D2H kopyalar;
chunk başına en fazla128 float D2H ile sonluluk denetler. Yeni yol bunları kullanamaz.
Mevcut `Run`, `ClearWeights`, `Stats`, host probe'ları, CLI varsayılanları ve v1/v2 dosyaları
korunur. Aynı session'da host/device çağrıları ardışık kullanılabilir; cache kimliği/politikası
aynıdır. Aynı session için paralel veya reentrant çağrı yoktur.

Yeni yol kendi cache policy/reader kopyasını oluşturmaz. İçte gerekli ortak yürütme mantığı
dar biçimde paylaşılabilir; davranış değiştirmeyen ayrıştırma ile yeni davranış ayrı incelenir.
CUDA başlıkları CPU-only tüketicilere zorunlu kılınmaz: GPU arayüzü ayrı CUDA-only header'dadır.

## Onaylı C++ sözleşmesi

Var olan `ProgressiveGemvIoDeviceView` yeniden kullanılır: `input/input_count`,
`bias/bias_count`, `output/output_count`. Bunlar non-owning, contiguous float aralıklarıdır.
Yeni bir tensor framework'ü, genel C ABI veya libtorch bağımlılığı eklenmez.

```cpp
// CUDA-only native/include/harpq/device_projection.hpp
[[nodiscard]] DeviceProjectionResult RunDeviceProjection(
    CachedChunkSession& session, const std::string& matrix_id,
    const ProgressiveGemvIoDeviceView& io, std::size_t prefix,
    cudaStream_t caller_stream);
```

Yeni `DeviceProjectionResult` yalnız CPU metadatasıdır; host aktivasyon vektörü içermez:

- `effective_prefix`, mevcut `ContainerGemvStop` stop nedeni;
- mevcut `WeightCacheCounters` çağrı deltaları ve `WeightCacheMemory` snapshot'ı;
- çağrının `device_workspace_bytes`, `host_status_bytes` değerleri;
- ödünç alınan `caller_input_bytes`, `caller_bias_bytes`, `caller_output_bytes`;
- ayrı `activation_h2d_bytes`, `activation_d2h_bytes`, `status_d2h_bytes` sayaçları.

Bu sonuç kopyalanabilir değer kaydıdır; packet pointer/lease veya mutable cache verisi kaçırmaz.
Session ve stream sahipliği devredilmez; çıktı belleğini çağıran ayırır ve serbest bırakır.
Ham pointer sınırı yalnız güvenilir süreç içi C++ tüketici içindir, bir güvenlik sandbox'ı değildir.

### Şekil, bellek ve yaşam süresi

1. Input sayısı matrisin original_columns, output sayısı original_rows ile eşleşir.
   Bias ya null/count0 ya da original_rows elemanıdır; boş olmayan view null olamaz.
2. Prefix tam1–4 ve matrisin stage sayısı içinde; byte/count adres aritmetiği overflow yapamaz.
   Float hizalaması ve output'un input/bias ile çakışmaması denetlenir; in-place desteklenmez.
3. Bütün payload pointer'ları session cihazında CUDA device memory olmalıdır. Pageable/pinned
   host pointer, mapped-host ve managed-memory fallback kabul edilmez. Cihaz ve owner thread
   eşleşmesi mevcut kurallarla doğrulanır; geçersiz cihaz/handle sessizce yeniden seçilmez.
4. View gerçek dtype/stride veya allocation boyunu tek başına kanıtlayamaz. Bildirilen boyutta
   canlı FP32 contiguous storage sağlamak çağıranın önkoşuludur; gelecekteki tensor bağlayıcısı
   dtype/stride/storage sınırını doğrular. Native kontrollerin keyfi dangling/out-of-bounds
   pointer'ı güvenle tespit ettiği iddia edilmez; böyle bellekle adversarial test yapılmaz.
5. Input/bias/output storage ve stream çağrı boyunca canlıdır; başka thread/stream eşzamanlı
   yazamaz/free edemez. Input ve bias salt okunurdur; başarılı çağrıda bitleri değişmez.
6. `caller_stream` aynı session cihazı/context'ine aittir ve input/bias üretimini sıralar.
   Başka producer stream varsa onun hazır olma bağımlılığını caller stream'e bağlamak
   çağıranın yükümlülüğüdür. Default stream geçerlidir; non-default/nonblocking stream de
   açıkça desteklenir. Active CUDA graph capture ve custom context bu ilk dilimde yoktur.

## Sıralama ve tamamlanma

Çağrı senkrondur: başarılı dönüşte output GPU'da tamamen hazırdır; çağrıya ait bekleyen
input/output/scratch tüketicisi kalmaz. Çağrıdan sonra başka bir stream çıktıyı tüketebilir.
CPU I/O'yu yönetebilir ve durum bekleyebilir; bu, aktivasyonları CPU'ya taşımak değildir.

Gerekli sıra:

```text
caller stream'de hazır input/bias → GPU finite kontrolü
→ committed başlangıcı → stage candidate seed hazır
→ [packet H2D hazır + candidate/input hazır] → GEMV → GPU finite kontrolü
→ bütün stage tamam ise commit → son pack kimlik kontrolü
→ caller output'a D2D yayınlama → tamamlanmayı bekle → başarılı dönüş
```

Nonblocking packet consumer stream'leri için gerekli bağımlılıklar açık event record/wait
ile kurulur; event bekleme kaydedilmiş doğru nesle bağlıdır. Event nesneleri ilgili iş
bitmeden yeniden amaçlandırılmaz veya serbest bırakılmaz. Host-side per-chunk completion
beklemeleri ilk dilimde korunabilir; aynı buffer başka stream'de erken kullanılmaz.
Sadece default-stream örtük davranışına ya da explicit `cudaDeviceSynchronize` ile tüm
cihazı bekletmeye dayanarak sıralama hatası gizlenmez. Allocator/runtime'ın örtük beklemeleri
olabilir; başka stream'lerin asla bloklanmadığı veya overlap sağlandığı vaat edilmez.

Gerekçe: CUDA12.0'da D2D memcpy dönüşü host tarafında tamamlanma beklemesi değildir;
event record kaydedildiği andaki stream işini yakalar, stream wait sonraki işleri ona bağlar.
Kaynaklar: [API synchronization](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/api-sync-behavior.html),
[event management](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/group__CUDART__EVENT.html),
[stream management](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/group__CUDART__STREAM.html).

## Finite kontrolü, stage işlemi ve hata semantiği

Input/bias sonluluğu GPU'da denetlenir; NaN/Inf geçersiz argümandır. Her hesaplanan chunk'ın
sonucu GPU'da denetlenir; nonfinite aritmetik hard failure'dır. İstenirse host'a her denetimde
bir `uint32_t` durum sözcüğü döner; float satırları veya aktivasyon örnekleri taşınmaz.
Normal başarılı çağrıda durum trafiği en çok `4 * (1 + computed_chunks)` byte'dır; başlangıç
giriş/bias taraması tek birleşik denetim sayılır. Durum buffer'ı yeniden kullanılmadan önce
ilgili GPU işi tamamlanır; hata bilgisi sticky kalıp sonraki çağrıya sızamaz.

| Durum | Gözlenebilir sonuç |
|---|---|
| Yanlış şekil/prefix/view/alias veya nonfinite input/bias | Açık argüman hatası; ağırlık cache/counter değişmez, session kullanılabilir. GPU değer kontrolünün küçük scratch/status maliyeti olabilir. |
| Yanlış owner thread/device, reentrant çağrı, poisoned session | Mevcut erişim reddi; yanlış cihaz/thread'de kurtarma veya tekrar deneme yok. |
| Eksik/başarısız optional residual I/O/CRC/codec | Önceki bütün stage'e fallback; kısmi stage çıktısı yayımlanmaz; effective_prefix/stop nedeni açık. |
| Bozuk/eksik base, dosya kimlik değişimi, internal cache corruption | Hard failure; çalışmaya başlanmış session poison olur, fallback diye gizlenmez. |
| CUDA/aritmetik hata, execution-phase allocation/counter taşması | Hard failure ve poison; tüketici sahiplikleri güvenle tamamlanır/temizlenir. |

Base her durumda gerekli; tek residual bağımsız çalıştırılmaz. Mevcut stage transaction,
discarded byte/chunk hesabı ve cache dependency closure aynı kalır. Cache'te tutulan geçerli
paketler, sonradan başarısız optional stage'in çıktı olarak commit edildiği anlamına gelmez.

Başarılı dönüş dışında çağıran output'u kullanamaz. Preflight hatasında output'a yazılmaz;
CUDA failure sırasında final D2D kopyasının kısmi gerçekleşmiş olması mümkün olduğundan tüm
hatalar için “output değişmedi” garantisi verilmez. GPU/context kurtarılamıyorsa mevcut
fail-stop teardown yaklaşımı korunur; yaşam süresi tehlikesi sessizce yutulmaz.

## Bellek ve trafik bütçesi

`C=packet_capacity_bytes`, `G=gpu_cache_bytes`, `R=ram_cache_bytes`; mevcut alignment,
slot ve admission kuralları değişmez. Registered staging=C, GPU streaming slot=C,
GPU retention=G, ordinary RAM retention=R. Sıfır G/R yine yürütülebilir.

Device yolunda session/call-owned activation workspace en çok
`(2 * original_rows + 128) * sizeof(float) + sizeof(uint32_t)` payload'dır:
committed/candidate, chunk scratch ve finite flag. Input'un ikinci device kopyası yoktur.
Caller input/bias/output bunun dışında ayrı raporlanır; toplam bellekten kaybolmuş sayılmaz.
Host finite-status payload en çok4 byte; mevcut bir-paket codec/metadata geçicileri ayrıca
kalır. Stream/event/control/allocator overhead'i bu payload formülüne dahilmiş gibi sunulmaz.
Session high-water alanları device ve host çağrılarını içerebilir; yeni per-call workspace
değeri ile geçmiş high-water birbirine karıştırılmaz.

`weight_h2d_bytes` yalnız ağırlıkları saymaya devam eder. GPU hit'te ağırlık SSD/H2D yok;
RAM hit'te SSD yok, staging/H2D var. Yeni başarılı device çağrısında aktivasyon H2D=D2H=0;
küçük status D2H ayrı sayılır. Test harness'inin ilk input upload'u ve son oracle readback'i
ölçülen operatör aralığının dışındadır; bunların da var olduğu açıkça raporlanır.
Constructor'ın zorunlu full-file SHA okuması korunur ve başlangıç I/O'su diye ayrılır.
Bu modül lazy-open bütünlük modeli veya toplam süreç/VRAM limiti getirmez.

## Teknoloji, dizinler ve kod stili

C++17/CUDA, mevcut CMake ve liburing; yeni pip/native bağımlılığı yok. Gerçek Linux kontrolünde
nvcc12.0.140, G++12.4.0, CMake3.28.3, sürücü580.178.04 vardı. İlk native modül libtorch'a
bağlanmaz; PyTorch2.7.1+cu126 ABI uyumunun doğrulandığını iddia etmez. İkinci modül bunu ayrıca
sınar; compiler/toolkit/driver kurulumu veya yükseltmesi otomatik çözüm değildir.

- `native/include/harpq/device_projection.hpp`: uygulanan CUDA-only public sınır.
- `native/src/`: mevcut session orchestration'ı ve dar device finite/ordering yardımcıları.
- `native/tests/`, `scripts/check_native_*.py`: native ledger, oracle ve yaşam süresi testleri.
- `tests/`: gerekiyorsa NumPy-only fixture/kanıt doğrulaması; torch zorunlu bağımlılığı yok.
- `docs/`: sonuç/karar/handoff; `build/` ve izole Linux çıktı kökü: Git dışı log/artifact.

Mevcut stil korunur: `harpq::native_runtime`, POD view/result, RAII sahiplik, sınırlarda
exception, CUDA launch yardımcılarında mevcut error-code biçimi. Ölçülen snapshot'lar
değiştirilmez; kullanıcı AGENTS.md düzenlemesi ve kongre metni dokunulmaz.

## Test stratejisi ve kabul kapıları

Her davranış için önce başarısız deterministik test. Başarı kapıları:

1. Tüm prefix1–4; biaslı/biassız, sıfır/rastgele, row/column tail, farklı matris/girdi çağrıları:
   NumPy `progressive_matmul` ile `atol=rtol=2e-4`, aynı fixture'daki eski native `Run` ile
   bit düzeyinde aynı FP32 çıktı; effective_prefix ve stop nedeni aynı. Tolerans sonuçlara
   bakılarak gevşetilmez. Tüm cache/paket/suffix-discard kararları da karşılaştırılır.
2. G/R bütçeleri `(0,0)`, `(2C,0)`, `(0,2C)`, `(2C,2C)`; cold/warm/pressure/clear,
   host→device ve device→host çağrı geçişlerinde doğru ortak cache yaşamı. Fixture çalışma
   kümesi en küçük cache'e sığmaz; eviction/dependency bypass gerçekten çalıştırılır.
3. Gerçek B1 seed20261103 q_proj/down_proj paketleri ve kaydedilmiş ilk teacher input satırı:
   dört prefix × iki matris, zero-retention ve mixed-cache yolları. Frozen B1 catalog hash'i
   `ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034` ile kaynak/payload
   doğrulanır. Yeniden fit veya model forward yok; bu gerçek matris operatör kanıtıdır.
4. GPU'da iki uyumlu projeksiyonu zincirle: ilk çıktı pointer'ı ikinci girdidir; yalnız testin
   sonunda readback yap. CUDA memcpy wrapper/ledger'ı gerçek copy yön/byte/pointer aralıklarını
   bağımsız sayar: operatör aralığında aktivasyon H2D/D2H sıfır, yalnız4-byte status okuması.
   Sayaçta sıfır yazması tek başına kanıt değildir; yanlışlıkla satır D2H ekleyen mutant yakalanır.
5. Non-default/nonblocking producer ve consumer, geciktirilmiş input/seed/output copy;
   host/caller stream hazır varsayımıyla yanlış sonuç çıkmamalı. Bir bağımlılık wait'ini kaldıran
   mutantı test yakalar. Başarılı dönüşte output readiness ve borrowed input/bias değişmezliği
   kanıtlanır; event/transfer/scratch, tüketici bitmeden free/reuse edilmez.
6. Geçersiz view/prefix/alias, NaN/Inf input/bias, nonfinite çıktı, optional residual bozulması,
   base/file identity/internal cache hatası, allocation/copy fault injection, clear/destruction
   sonrası sızıntı yokluğu. Gerçek illegal access/context crash yerine kontrollü test enjeksiyonu
   kullanılır. Çoklu GPU gerektiren alt test tek4090'da açık gerekçeyle skip olabilir; ana
   CUDA/io_uring/O_DIRECT yolu unavailable ise kabul kapısı FAIL, CPU fallback değil.
7. CUDA allocation ledger workspace üst sınırını ve G/R/C rezervasyonunu doğrular. Host oracle
   dense matrix'i yalnız test fixture'ıdır; native yürütme dense weight veya input clone ayırmaz.
   Baseline CPU testleri, smoke/goldens ve native CTest regresyonları iki uygun ortamda geçer.

Bu kapılar performans hedefi değildir. Yeni native sonuçlar hardware/driver/toolkit/fs, kaynak,
paket hash'leri, prefix, input ve bütçelerle kaydedilir. TTFT/token-s, overlap, KV, full-model
kalite veya toplam-model VRAM kazanımı bu modülün sonucu sayılamaz. Başarılı küçük zincir,
`streamed-tinyllama` tamamlandı demek değildir.

## Komutlar

Aşağıdaki temel komutlar mevcut araçlardır; gerçekleşen koşular `docs/HANDOFF.md` içindedir.
DP2 ile `native.device_finite` eklendi; diğer özel hedef/CLI'lerin uygulama durumu görev
listesindedir. Mac'te kullanıcı onayıyla yalnız proje içi CMake3.28.3 kuruldu.
Linux komutları yeni, temiz ve hash'i kaydedilmiş checkout'ta; önce CPU kapısı, sonra CUDA.

```sh
# Mac: CPU reference; yeni CUDA performans çıkarımı yapılmaz
make test smoke golden-check PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
build/tools/cmake-3.28.3/cmake/data/bin/cmake -S . -B build/device-projection-cpu -DHARPQ_ENABLE_CUDA=OFF -DHARPQ_ENABLE_IO_URING=OFF -DBUILD_TESTING=ON -DPython3_EXECUTABLE=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
build/tools/cmake-3.28.3/cmake/data/bin/cmake --build build/device-projection-cpu --parallel 4
build/tools/cmake-3.28.3/cmake/data/bin/ctest --test-dir build/device-projection-cpu --output-on-failure

# Linux: kaynak/ortam ve CPU doğrulaması CUDA uygulamasından önce
git status --porcelain
git rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvidia-smi --query-compute-apps=pid,process_name --format=csv
/usr/bin/nvcc --version
/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python -m pip check
PYTHONPATH=src /home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python -m harpq.cli profile-host --output build/device-projection-host.json
make test smoke golden-check PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python

# Linux: açık CUDA/io_uring zorunluluğu, GCC12 ve RTX4090 mimarisi
cmake -S . -B build/device-projection-cuda -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DPython3_EXECUTABLE=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python -DBUILD_TESTING=ON
cmake --build build/device-projection-cuda --parallel 4
ctest --test-dir build/device-projection-cuda --output-on-failure
```

## Yetki ve açık karar

- Her zaman: mevcut format/default ve integrity kontrollerini koru; test-first ilerle;
  gerçek byte/memory ledger ile doğrula; unsupported platformu açık raporla; handoff güncelle.
- Önce sor: yeni dtype/batch/async-return sözleşmesi, PyTorch/ABI bağlayıcısını bu modüle alma,
  yeni bağımlılık veya ortam değişikliği, cache politikası/integrity gevşetme, format değişikliği,
  tam-model/PPL/MoE deneyi, push/merge.
- Asla: aktivasyonu gizlice CPU'ya indir, full dense ağırlıkla fallback yap, tanısal S-grid'i
  v2'ye geçir, KV'yi SSD'ye yaz, eski deneyleri overwrite et, büyük artifact/secret commit et.

Onaylanan sınır: **senkron, çağrı başına bir FP32 GPU vektörü ve yalnız metadata döndüren
native operatör**. Açık sözleşme sorusu kalmadı. DP0–DP8 plan/görev onayı da alındı;
aynı modül haritası veya sözleşme için tekrar onay istenmez. İkinci modülün tensor bağlayıcısı
ve gerçek model yürütmesi ayrı sözleşmede tanımlanır.
