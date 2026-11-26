# Mixtral ilk decoder bloğu: gerçek ağırlık testi için hazırlık

**Güncel durum:** [Eğitilmiş ilk blok RTX 4090'da doğrulandı](MIXTRAL_PRETRAINED_BLOCK0.md).
Aşağıda bundan önce yapılan sentetik hazırlık ve gerçek deneyin kabul ölçütleri var.

**İlk hazırlık deneyi:** Çevrimdışı adaptör ve karşılaştırma RTX 4090'da küçültülmüş
sentetik bir safetensors dosyasıyla doğrulandı. Resmî checkpoint'in ilk
bloğuna ait **eğitilmiş ağırlıklar bu deneyde kullanılmadı**. Dolayısıyla
bu çalışma ne Mixtral dil kalitesi ne de tam modelin çalıştığına kanıttır.

Ek kontrol: [seçilen uzmanlarla sekiz uzmanı aynı girdide çalıştırma ve
dosya/ofset düzeyinde I/O karşılaştırması](MIXTRAL_EXPERT_TRAFFIC.md).

Önceki [uzman paketi deneyi](LAZY_EXPERT_PACKS.md) yalnız MoE alt bloğunu
sınıyordu. Burada gerçek checkpoint isimli dört attention matrisi, router
ve iki RMSNorm ağırlığı ile 8×3 uzman projeksiyonu tek `MixtralDecoderLayer`
içinde bağlanır. Yönlendirici artık kodla sabitlenmez: ağırlığı **verilen
kaynak dosyadan** gelir. İlk katmanın girdisi dört sabit ID'nin
`[1,415,7212,349]` embedding satırlarıdır; tüm tablo yüklenmez. Bunlar sabit
girdilerdir, modelin ürettiği tokenlar değildir.

## Yürütme ve kabul ölçütü

1. Çevrimdışı hazırlıkta ilk shard'ın boyutu ve SHA-256'sı, config ve index
   doğrulanır. Dört attention matrisi bir v2 paketinde; sekiz uzmanın her
   biri ayrı v2 paketindedir. 28 matrisin her birinde bir gerçek kaynak tile'ının
   kod/scale bitleri dört aşamada da bağımsız NumPy kuantizeriyle karşılaştırılır.
2. GPU akışı `meta` blokla başlar. Yalnız gate ve iki RMSNorm model parametresi
   yerleşiktir. Dört attention matrisi ile yalnız yönlendirilmiş uzman satırları
   native paketten hesaplanır. Sıfır ağırlık cache'i, en çok iki açık uzman
   oturumu. İlk üç pozisyon birlikte, dördüncü pozisyon önceki GPU KV ile
   yürür. Önceki K/V satırlarının değişmediği ayrıca denetlenir.
3. Ayrı süreçte aynı kuantize ağırlıklar yoğun matrislere açılır. Dört
   pozisyon tek geçişte, nedensel maske ile yürür. Her W2/W4/W6/W8 için
   gizli çıktı, router logitleri, K ve V sonlu ve `atol=rtol=0.002` içinde,
   her pozisyonun sıralı ilk iki uzmanı tam eşit olmalıdır. Çağrılar, uzman
   yeniden açılışları ve gerçek SSD/H2D paket baytları ayrıca denetlenir.
4. Üçüncü süreç **kuantize edilmemiş** aynı kaynak dosyasını FP32 hesapla
   çalıştırır; gate, norm ve giriş satırlarını paketli yoldakilerle karşılaştırır.
   Bu referansa göre gizli çıktı göreli L2 farkı ve sıralı top-2 korunumu
   raporlanır, kernel eşdeğerliği ile karıştırılmaz. Ham shard'ı paketli
   akışa vermek hata olarak reddedilir.

**Ölçülen test:** Ubuntu 24.04.4, RTX 4090, Torch 2.7.1+cu126,
Transformers 4.51.3, eager attention, TF32 kapalı, batch=1. Sentetik
BF16 ağırlık; hidden=256, FFN=512, 4 attention/2 KV head, 8 uzman.
Dört prefix ve dört pozisyonda tüm yoğun-paketli kontroller geçti; dört
kontrol tensörü ve tüm prefix'ler üzerindeki en büyük mutlak fark
**2,3842×10⁻⁷**. Kaynak ağırlığa göre top-2 aynı kalan pozisyon sayısı
sırasıyla 2/4, 3/4, 3/4, 3/4: kernel eşdeğer olsa da kuantizasyon
yönlendirmeyi değiştirebilir. Sentetik sayılar gerçek Mixtral'e genellenmez.
Temiz kaynakta paketleme dahil toplam tekrar aynı rapor SHA-256'sını verdi:
`1c988c9a56bd0c9cd3171fade98a84a1ddc00cb7456ed33f78900c81633816ff`.

## Gerçek dosya için sınır

Resmî metadata üzerinde bloğun 31 parametresinin şekli ve giriş tablosunun
ilk shard'da olduğu ayrıca denetlendi. Hidden=4.096, FFN=14.336, 32 attention
ve 8 KV head. **Dosya indirmeden hesaplanan** v2 boyutu 9.536 paket,
**1.576.796.160 B** hizalanmış pack ve **229.376 B** paylaşılan FP32 değer
(iki norm, gate ve dört girdi satırı); index/manifest ve dosya başlıkları
ayrıdır. Kaynak bir dosya: **4.892.809.584 B**, [sabit revizyon, SHA ve
lisans](LARGE_MODEL_PILOT.md). İlk deney için toplam disk planı **16 GiB**
(var olan CUDA/Python ortamı hariç); 19 shard veya tam model indirilmez.
Tam model üretimi ya da bir dergi için kalite/performans sonucu bu kapının
dışındadır.

### Dört konumu gruplayınca kaç uzman okunur?

`preflight_mixtral.py` resmî config ve indeks SHA'larını kontrol ettikten
sonra ilk blok için `block0_route_geometry` de verir. Aşağıdaki sayıların
tamamı **paket geometrisi**: aynı v2 düzeni, W4 (iki aşama), sıfır ağırlık
tutma, her gerekli paketi geçişte bir kez okuma. Süre, gözlenen router
kararı, eğitilmiş ağırlık çıktısı veya gerçek SSD sayacı değildir.
Embedding, vocabulary head, router, norm, KV ve açılış baytları dahil değil.

| İlk bloktaki durum | Farklı FFN uzmanı | Hizalı projeksiyon okuması (B) |
|---|---:|---:|
| Aynı şekilli tek FFN'li dense kontrol | 1 | 118.620.160 |
| Bir Mixtral konumu, gerçek top-2 kuralı | 2 | 214.302.720 |
| Dört konum aynı uzman çiftine giderse | 2 | 214.302.720 |
| Dört konum tamamen ayrık çiftlere giderse | 8 | 788.398.080 |

Sebep: bir 2-bit aşamada attention 11.468.800 B, **bir** uzmanın üç
projeksiyonu 47.841.280 B. Üstteki dense geometrisinin 32 katman × tek
aşaması, mevcut gerçek Mistral paketinin 1.897.922.560 B aşama boyuyla
eşleşir. Sekizde iki seçmek tüm uzmanları açmaktan ucuzdur; **Mistral-7B'den
az veri taşımak anlamına gelmez**: bu aynı W4/sıfır-cache varsayımında
top-2 kolu token başına yaklaşık 1,81 kat fazla projeksiyon baytı gerektirir.
32 katmanda seçilen projeksiyonlar 12.616.466.432 ağırlık elemanına karşılık
gelir; bu tüm checkpoint parametrelerinin veya token başına ölçülmüş
belleğin sayısı değildir.

Dört doğru konumu ayrı çalıştırma 857.210.880 B/blok eder. Tek geçişte
uzman çiftleri aynıysa %75, tamamen ayrıysa yalnız %8,03 hizalı bayt
tasarrufu mümkün. Reddedilen adaylarda yayımlanan token başına maliyet
daha yüksek olabilir. Bu yüzden gerçek shard geldiğinde yalnız top-2
doğruluğunu değil, aynı geçişte seçilen **farklı uzman sayısını**, gerçek
SSD/H2D baytını ve yayımlanan token sayısını birlikte kaydet.
Dense modeldeki [geçmişten öneri deneyi](JOINT_HISTORY.md) bu kanıtın yerini tutmaz.

Ubuntu'da kaynak `b859d5e`, 995 parametre adı ve şekli `meta` üzerinde;
CUDA görünmez, yeni ağırlık yok. `harpq-second-ram.FS0bDq/mixtral-route-geometry.json`
SHA-256 `9eebc522ffc297be15ec7438cbcd6fd7e2c7772918edd93239b569d2b36ff6ae`.
Sabit ilk shard geldiğinde gerçek blok deneyi bu metadata çıktısından
ayrı bir kanıt üretmelidir.

Ubuntu'da kaynak `dda800b`, çalışma `/home/ilkergalipatak/harpq-mixblock.lzQO1n`.
Aşağıdaki komut **ağa çıkmaz**. `SHARD` sadece kullanıcı tarafından sağlanan
veya ayrıca kapsamı belirlenmiş, sabit ilk dosya olduğunda kullanılabilir:

```sh
E=/home/ilkergalipatak/harpq-mixblock.lzQO1n
META=/home/ilkergalipatak/harpq-signal.UUfSZJ/mixtral-metadata
LIB=/home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda/native/cuda/libharpq_torch_projection.so
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$E/verified"
# Sentetik tekrar; çıktı dizini yeni olmalı.
bash scripts/mixtral_block_pilot.sh fixture "$E/mini-source" \
  "$E/mini-source/model-00001-of-00019.safetensors" "$LIB" "$E/fixture-new"
# Gerçek ilk shard sağlandığında:
# bash scripts/mixtral_block_pilot.sh pretrained "$META" "$SHARD" "$LIB" "$E/pretrained-first"
```

Başarı kanıtı `pretrained-first/audit.json` içinde `kind=pretrained`, sabit
resmî kaynak SHA ve dört tamamlanmış karşılaştırmadır. Sentetik receipt veya
yanlış boyuttaki dosya bu modda reddedilir.
