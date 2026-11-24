# Tam model sözleşmesi: streamed-tinyllama

2026-11-24 · **Onaylı pilot sözleşmesi.** Deney sonucu bu sözleşmeden ayrı kaydedilir.
[Onaylı kapsam haritası](../CAPABILITY_MAP_STREAMED_MODEL.md) içindeki ikinci modüldür.
Sağlayıcısı [doğrulanmış native GPU projeksiyonudur](DEVICE_PROJECTION.md).

## Amaç ve kabul edilecek gösterim

Ubuntu/RTX 4090'da **tek bir süreçte, bütün 22 katmandan geçerek** yerel TinyLlama-1.1B
ile dört yeni greedy token üretmek. Her token adımında sıra gelen projeksiyonun gerekli
2-bit paketleri cache'den veya SSD → kayıtlı RAM → GPU yolundan alınır. Aktivasyonlar,
attention, norm, SiLU, residual toplama, logits ve aktif KV GPU'da kalır. CPU çağrı
sırasını ve I/O'yu yönetir. Aynı tokenları veren *ayrı* bir yoğun referans gerekir;
streaming sürecinde yoğun bir projeksiyona geri düşmek deneyin başarısızlığıdır.

## 24 Kasım ön kontrolü: ölçülenler ve henüz ölçülmeyenler

| Ubuntu'da salt okunur doğrulanan | Sonuç |
|---|---|
| B1 artifact-set.json SHA-256 | `ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034`; seed 20261103 |
| Yerel config ile oluşturulan gerçek Transformers meta iskeleti | 201 adlandırılmış parametre; **hepsi meta**. Katalogdaki 154 projeksiyonun hepsi isimle eşleşti. Bu bir forward değildir. |
| 154 orijinal manifest ve envanter | Hash'ler katalogla eşleşti. Toplam 12.320 kayıt; özgün indekslerin boyutları toplamı 5.930.297 bayt. |
| Manifestlerdeki paket boyutu | Her aşama 268.894.208 bayt; dört aşama 1.075.576.832 bayt. Birleşmiş indeksin boyutu henüz ölçülmedi. |
| Orijinal safetensors başlığı | Tensorlar F32; projeksiyon dışı 47 tensörün toplam payload'ı 524.656.640 bayt. Embedding ve lm_head bağlı değil; ikisi de hesaba girer. |
| Yerel yazılım | torch 2.7.1+cu126, transformers 4.51.3, safetensors 0.5.3. Native kanıt CUDA toolkit 12.0.140/sm_89/G++12 ile alındı. Aynı süreçte tensor/stream köprüsü henüz denenmedi. |

Bu kontrol model verisini yüklemedi; checkpoint'in tüm payload'ları bu turda yeniden
hash'lenmedi. Hazırlamada B1 katalog zincirinden 154 kaynak indeks, pack ve özgün model
dosyaları doğrulanmadan ölçüm başlatılmaz.

## Modelin dosya ve bellek sınırı

- **Offline hazırlama:** Var olan v2 paketlerini, matris/prefix kimliklerini ve bağımlılıkları
  koruyarak **tek, çok matrisli v2 container** oluştur. Paketleri hizalı olarak akışla
  kopyala; yalnız fiziksel offset ve buna bağlı indeks/pack kimlikleri yeniden hesaplanır.
  Kaynak/hedef packet ID, uzunluk, logical payload SHA, CRC ve dependency eşleşmesi;
  4096 hizası, stage sırası ve özgün kullanıcı metadatası doğrulanır. Yoğun ağırlığa
  açmak, yeniden quantize etmek veya v3 biçimi gerekmez. Yeni dizine yaz, manifesti en
  son yayımla. Yeni indeks mevcut 100.000 kayıt/64 MiB sınırına uymazsa sınırı büyütme.
- **Projeksiyon dışı kaynak:** Offline aşamada yalnızca izin listesindeki 47 tensörü
  ayrı bir veya birkaç safetensors dosyasına, tek tek, aynı F32 bitleriyle çıkar.
  Config ve tokenizer'ı da doğrula. Girdi/çıktı hash'i, ad, dtype, şekil ve boyutları
  kaydet. Bu bir 47-tensör kopyasıdır; 154 projeksiyon bu yan dosyalara giremez.
  Hazırlamanın disk/bellek maliyetini çıkarıma yazma. Özgün dosyaya dokunma.
- **Çalışma zamanı:** Offline ve taze süreçte yalnız hazırlanan küçük yapılandırma,
  ortak tensörler ve v2 container verilir. Orijinal model dosyasının ve yoğun referans
  dizininin bulunmadığı bir çalışma kökünde de aynı test geçer. Meta iskeletteki
  22 × (q,k,v,o,gate,up,down) lineer yerine ağırlık parametresi olmayan çağrıcı bağlanır.
  Yalnız 47 ortak parametre CUDA F32 olarak materialize edilir. RoPE gibi **parametre
  olmayan** buffer'lar config'den cihazda doğru oluşturulur ve referansla kontrol
  edilir. Kalan meta tensor, tam-model state_dict, toplu `to_empty` veya çalışma
  zamanında dense projeksiyon tahsisi kabul edilmez. [PyTorch meta](https://docs.pytorch.org/docs/2.7/meta.html)
  ve [safetensors seçmeli okuma](https://huggingface.co/docs/safetensors/en/index).
- **Tek oturum, model genelinde bütçe:** C=256 KiB kayıtlı RAM ve ayrı C=256 KiB GPU
  streaming alanı. İki retention deneyi (G,R)=(0,0) ve (8 MiB,32 MiB).
  154 ayrı cache/slot açılamaz. Her iki bütçe de base paket toplamından küçüktür.
  Tüm dosyanın açılış SHA taraması korunur ve ayrı sayılır: doğrulamayı okumak,
  bütün ağırlıkları sürekli RAM/VRAM'de tutmak değildir.

## Tensor sözleşmesi ve aritmetik

PyTorch yalnız model orkestrasyonu ve GPU'daki projeksiyon dışı işlemleri yürütür.
Özel, süreç-içi bağlayıcı gerçek CUDA FP32 tensörünün sahibi, şekli, cihazı, hizası,
contiguity'si ve storage sınırını kontrol eder; tensor ile aktif PyTorch stream'ini
mevcut `RunDeviceProjection` operatörüne ödünç verir. Sadece varsayılan stream
varsayımı, NumPy/CPU staging ve sonradan global cihaz senkronizasyonuyla yarış gizlemek
yok. Deney inference-only, batch=1 ve adım başına tek token; prefix 1–4. İlk pilot
**F32**; TF32/autocast kapalı, eager attention açık, deterministik ayarlar kaydedilir.
FP16/B1 kalite skorları bu deneyin eşdeğerlik referansı değildir.

Başarı dönüşünde çıktı hazır, girdiler değişmemiş ve sahiplik çağıranda kalmış olmalı.
Yanlış tensor/cihaz/sahip thread ve bozuk base sessizce dönüştürülmez. Opsiyonel bir
residual kullanılamazsa native'in bütün-stage fallback'i, efektif prefix ve sebebi
üst katmana taşınır; nominal sayısal kabul koşusunda fallback başarı sayılmaz.
Çalışma ortamında ABI/stream smoke başarısızsa durulur: toolkit veya PyTorch gizlice
yükseltilmez. Model arayüzü çıkarım içindir; genel serving API'si tasarlanmıyor.

## Deney protokolü: sonuç görülmeden sabitlenen koşullar

1. Yerel tokenizer'la doğrulanan iki girdi: “Hello world” = `[1,15043,3186]`,
   “The sky is” = `[1,450,14744,338]`. Her biri için dört yeni token, sampling yok.
   EOS görülürse kaydet; sabit uzunluklu doğruluk deneyi yine dört ID karşılaştırır.
   Prompt tokenları da ardışık işlenir; KV ikinci ve sonraki adımlarda **yeniden
   hesaplanmaz**. Normal oturumda her forward adımında 154 projeksiyon olmalı;
   dört yeni token için adım sayısı `prompt_uzunluğu + 3`.
2. İki prompt × iki bellek bütçesi × iki sabit prefix (2 ve 4; 4-bit/8-bit)
   = **8 bağımsız uçtan uca koşul**. Ek bir koşul: ilk prompt, karışık bütçe;
   prefill prefix=2, ilk decode forward'dan itibaren prefix=4. Geçmiş KV korunur;
   referans aynı geçmişi izler. Bu bir değişken hassasiyet testi, otomatik
   kalite/gecikme politikası veya MoE yönlendiricisi değildir.
3. Referans ayrı süreçte aynı v2 verisini belirtilen prefix'e F32 olarak açar ve
   aynı config/ortak tensörler, aynı attention ve token geçmişiyle dense linear
   çalıştırır. Kimlikleri dondurur. Modelin rastgele başlangıç/reference çıktısı
   oracle değildir. Ölçülen streaming sürecine referans ağırlığı ya da referans
   tokenları enjekte edilmez.
4. Her adımda 32.000 logits'in sonluluğu, aynı efektif prefix geçmişi, doğru
   KV uzunluğu ve dört greedy tokenın birebir eşitliği gerekir. Aynı token
   geçmişinde tüm logits için sabit `atol=rtol=2e-3`; maksimum mutlak hata ve
   en yakın iki logit arasındaki fark raporlanır. Kayıtlar ayrı doğruluk koşusunda
   alınır; CPU'ya oracle readback'i zaman/transfer ölçümüne dahil edilmez. Yakın
   eşitlik veya başarısızlıkta sonucu sakla, eşiği sonuca bakarak gevşetme.
5. Trafik koşusunda yalnız token kimlikleri, zorunlu küçük durum/ölçüm metadatası
   dışarı çıkabilir. Katmanlararası aktivasyon, logits vektörü ve KV host'a taşınmaz.
   Native ledger tek başına PyTorch işlemlerini görmez: tam model aralığını kapsayan
   ayrı CUDA kopya gözlemi, bilinçli fazladan D2H aktivasyon kopyasını yakalayan
   pozitif kontrol ve açıklanamayan transferde başarısızlık gerekir. Gözlem aracı
   mevcut değilse bu kapı “kanıtlanmadı” kalır. İlk giriş ve son token readback'leri
   açıkça sınıflanır. Referans, doğruluk izlemesi ve zamanlama ayrı tutulur.
6. Her taze süreç için açılış taraması, prefill ve decode ayrı: istekler, efektif
   prefix'ler, SSD logical/physical bayt, H2D ağırlık, durum D2H, GPU/RAM hit/eviction
   ve bayt/token. Peak RSS, native payload ve PyTorch allocated/reserved ayrı; mümkün
   olduğunda süreç GPU örnekleme aralığı da belirtilir. Örneklenmiş değer kesin tepe
   veya native bellekle toplanabilir bağımsız değer değildir. KV'nin cihazı, dtype'ı
   ve gerçek storage baytı; 47 ortak tensor, metadata, aktivasyon ve workspace ayrıca
   raporlanır. TTFT ve üç decode aralığını ham ver; dört tokenla p95 veya hız üstünlüğü
   iddiası yapılmaz. İki bütçede aynı çıktı ama sıfır hız kazancı geçerli bulgudur.

## Kod, test ve komut sınırı

Ürün kodu: `native/` altında isteğe bağlı Linux/CUDA bağlayıcısı, `src/harpq/`
altında model/paket desteği; CPU paketinin import'u torch/CUDA gerektirmeyecek.
`scripts/` hazırlama, referans ve ölçümü ayrı komutlar/süreçler olarak barındırır;
`tests/` küçük deterministik negatif testler, `native/tests/` cihaz ve yaşam süresi
kontrolleri. Var olan Python snake_case, C++17 RAII ve açık hata semantiği korunur.
Arayüz örneği (taslak): `y = session.project(matrix_id, x_cuda, prefix=2)`.
Hazırlama/dosya doğrulama CPU testinde, sayısal ve transfer doğrulama gerçek RTX'te
çalışır. Testler eksik/fazla projeksiyon, yanlış ortak tensor, hash, yanlış stream,
bozuk paket, nominal koşuda düşmüş prefix ve kopya muhasebesindeki kaçakları reddeder.

Bugün çalışan geri uyumluluk kapıları (önceki temiz Linux checkout'unda):

```sh
cd /home/ilkergalipatak/harpq-dp7.6S2CdF/src
pilot_py=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
make test smoke golden-check PYTHON="$pilot_py"
ctest --test-dir build/cuda --output-on-failure -R '^native.device_projection'
```

Tam pilot için [sonuçlar ve tekrar çalıştırma](STREAMED_TINYLLAMA_PILOT.md).
Temiz yeni checkout ve yeni çıktı dizinleri kullanılır, katalog SHA sabittir:

```sh
catalog=/home/ilkergalipatak/harpq-w4-baseline.jd5fYi/artifact-set.json
model=/home/ilkergalipatak/harpq-model-pilot.XXprIs/assets/model
PYTHONPATH=src "$pilot_py" scripts/prepare_streamed_tinyllama.py --catalog "$catalog" --model "$model" --seed 20261103 --output ../prepared
PYTHONPATH=src "$pilot_py" scripts/check_streamed_tinyllama.py --mode reference --prepared ../prepared --output ../oracle
PYTHONPATH=src "$pilot_py" scripts/check_streamed_tinyllama.py --mode stream --library build/cuda/native/cuda/libharpq_torch_projection.so --prepared ../prepared --output ../stream
PYTHONPATH=src "$pilot_py" scripts/check_streamed_tinyllama.py --mode audit --oracle ../oracle --stream ../stream --output ../report
```

**Her zaman:** kaynak/binary/konfigürasyon kimliği, koşul ve başarısız denemeleri
sakla; kullanıcı dosyalarına dokunma. **Önce sor:** yeni bağımlılık, model/driver
indirme, dtype/batch değişimi, otomatik scheduler, Mistral veya Mixtral deneyine
geçiş. **Asla:** gizli dense fallback, bütün modeli yükleyen çıkarım, aktif KV'yi
SSD'ye yazma, ağır çıktıları/erişim bilgilerini Git'e koyma. Kullanıcı bu tek oturumlu
F32 dört-token pilotunu yerel paketlerle çalıştırmayı onayladı.
