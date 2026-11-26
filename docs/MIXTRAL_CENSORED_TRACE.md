# Mixtral yönlendirme kayıtlarında gerçekten görülen erken çıkarmalar

**Analizden ve saatlerden önce sabitlenen kapsam.** [Yayımlanmış girdi ve olay
tabloları](https://github.com/KenSu223/MOE/tree/133e771294f8d4b4a893e8b844da55a76f3ad2e3/results/mixtral_bos_writer_routing):
BF16 Mixtral-8x7B-v0.1, BOS, WikiText-103 test. Bu veriler **prefill** sırasında
toplanmıştır; modelin kendi ürettiği yanıtların decode izi değildir.
[Yakalama](https://github.com/KenSu223/MOE/blob/133e771294f8d4b4a893e8b844da55a76f3ad2e3/scripts/ext11_writer_routing.py)
ve [yayın filtresi](https://github.com/KenSu223/MOE/blob/133e771294f8d4b4a893e8b844da55a76f3ad2e3/scripts/ext11_writer_routing_analyze.py)
aynı commit'ten: tam top-2 kimlikleri ham dizilerde, yayımlanan tabloda
ise yalnız ilan edilmiş katman–uzman listesinin her seçimi var. Son konum
tablosu da aynı filtreyi kullanır. Eksik kimliği uydurma.

1. 1.100 WikiText penceresinin tamamı, her birinde BOS hariç 127 girdi,
   izlenen 11 katman. İstek veya katman sınırını geçme. İki farklı
   uzman izlendiğinde ikisi de bilinir; daha azı izlendiğinde 28 olası
   çiftten yalnız gözlemle uyumlu olanları tut.
2. Ardışık tek-token çalıştırmayı *varsayarsak*, iki oturum ve artan
   uzman sırası için bir yeniden açılış ancak `min(önceki)==max(şimdiki)`
   ise önlenir. Her pencere–katman için eksik kimliklerin bütün mümkün
   tamamlamaları üzerinden en küçük ve büyük toplamı hesapla. Pencere
   içindeki bir konum iki komşusunda da **aynı** çift olmalı. CPU çözümünü
   RTX 4090'da bağımsız 28×28 geçiş matrisiyle her pencere–katmanda doğrula.
   Tanımlanabilen bitişik çiftlerin oranı koşullu tanıdır, nüfus tahmini
   değildir. Yeni basamak için yeterli veri yoksa nokta tahmini verme.
3. Tam gözlenmiş iki ardışık çiftte tam bir ortak uzman bulunan örneklerden,
   pencere/katman/konum leksikografik sırasındaki **ilk fırsat** ve **ilk
   fırsat olmayan** geçişi al. İkisi de var ise sıralı kimlik kümelerini
   HARP-Q native W6 uzman yükleyicisinde tekrarla. Sıra kümeleri gözlenmiştir;
   aktivasyon, gate katsayıları ve 8 FFN yerine mevcut Mistral-7B deney
   paketi/kontrollü gate kullanılır. Bu, eğitilmiş Mixtral'in uçtan uca süresi değil.
4. İki canlı oturum × 256 MiB GPU ağırlık cache'i; RAM ağırlık saklama yok.
   Önce ilk konumu çalıştır, sonra yalnız ikinci konumun tam uzman bloğunu
   host saatiyle ölç: gate, ek senkronizasyon, oturum açma, okumalar, CUDA
   kopyaları, hesap ve son CUDA senkronizasyonu dahil. Derlemeyi ve sonuç
   yazımını saat dışında bırak. Her kol temiz süreç ve soğuk özel dosyalar.
   Her örnekte dört eşlenik tekrar; korumasız/korumalı (AB), BA, BA, AB.
   Çıktılar bit düzeyinde aynı ve bağımsız yoğun hesapla tolerans içinde
   olmalı. Dört eşleşmenin her birinde en az %5 iyileşme yoksa o örnekte
   güvenilir hız kazancı yorumu yapma. İki sınıfı bir “token/s” sayısına
   birleştirme; ağdan yeni ağırlık veya gerçek kullanıcı isteği yok.

## Yayımlanan iz neyi belirliyor?

İki bağımsız hesap **12.100/12.100** pencere–katman için iki uçta da
aynı sayıyı verdi. CPU hesaplaması önceki çiftin küçük, sonraki çiftin
büyük kimliğine göre durumları birleştiriyor. RTX 4090 uygulaması 28×28
geçişin her biri için iki oturum politikasını ayrı ayrı simüle ediyor.
Her konumda gözlenmiş küme, olası top-2 çiftinin izlenen uzmanlarla
kesişimine **eşit** olmak zorunda. Son konumlar ayrıca ayrı yayımlanan
tablo ile karşılaştırıldı. İki komşu geçişi ayrı ayrı eniyilemek doğru
değil: ortadaki token iki farklı uzman çiftine sahip olamaz.

| Ölçü | Sonuç |
|---|---:|
| Konumlar arası geçiş (BOS ve pencere sınırı hariç) | 1.524.600 |
| Her iki konumun da iki uzmanı kesin belirli | 10.001 (%0,6560) |
| Bu 10.001 geçişte kesin erken çıkarma fırsatı | 964 |
| Bütün eksik kimlikler tutarlı tamamlandığında en az / en çok | 1.179 / 1.007.391 |
| Tüm geçişlerde gözlemle uyumlu oran | %0,0773 – %66,0758 |

Son satır **güven aralığı değil**. Yalnız yayımlanan seçimler ve top-2
kısıtı altında her iki uç da erişilebilir; özgün modelin o tamamlama
yollarını üreteceğini söylemez. Tam görülen geçişlerdeki %9,64 de genel
oran değildir: yayın, belirli uzmanları isimleriyle seçiyor. Buna karşılık
1.179 alt sınırı, tam gözlenmiş örnekleri saymaktan fazlasını gösterir:
komşu konumların kısıtları 215 ek fırsatı zorunlu kılar. Alt sınırın 501'i
katman 20'den, 678'i katman 21'den geliyor. Kayıtlı olaylar gerçek bir
**ön dolumdan**; bu oranlar ne çalışmadaki guard'ın prefill'de devrede
olduğu ne de autoregresif üretimdeki isabet oranının ölçüldüğü anlamına gelir.

Önceden seçilen kuralla iki örnek aynı üç uzmanı ters yönde dolaşıyor:
katman 20'de pencere 0 (kaynak istek 8299), konum 65→66:
`[5,6] → [0,5]`; pencere 1 (8300), konum 19→20: `[0,5] → [5,6]`.
Parantezler gate puanı sırası değil, yürütme sırasındaki uzman kimlikleridir.
İkinci yön de bir uzmanı tekrar kullanır; yalnız birinci yönde normal LRU
o uzmanı hesaplanmadan hemen önce çıkarır.

## Aynı geçişin iki yönü: gerçek SSD → RTX 4090

Ubuntu 24.04.4 / Linux 6.11.0-28, Samsung 980 PRO 2 TB, ext4,
RTX 4090 (24.564 MiB), sürücü 580.178.04, Torch 2.7.1+cu126,
Transformers 4.51.3. FP32, TF32 kapalı, batch 1, uzman başına 256 MiB
GPU ağırlık bütçesi, RAM ağırlık cache'i sıfır. Her temiz süreçte özel
57 paket/katalog dosyasının **374.873 sayfası** soğuk doğrulandı. İlk
tek-token blok çağrısı kendi iki uzmanını yükledi. Aşağıda, aynı süreçte
hemen sonraki **ikinci** çağrının host saati; her kolun medyanı ve tüm
eşlenik iyileşmelerin aralığı. İki işlemin saatleri toplanmadı.

| Tek token için uzman geçişi | Korumasız → korumalı medyan | Eşlenik süre azalması (4 tekrar) | İkinci adımın SSD / H2D değişimi |
|---|---:|---:|---:|
| [5,6] → [0,5] | 1.702,0 → 899,9 ms | %46,80 – %47,28 | 287.047.680 → 143.523.840 B / 280.790.784 → 140.395.392 B |
| [0,5] → [5,6] | 893,0 → 889,2 ms | −%0,13 – +%0,91 | Değişmedi: 143.523.840 B / 140.395.392 B |

İlk yönde ikinci adımda iki yerine tek uzman açıldı; 1.728 paket
isteğinin 864'ü GPU isabetine dönüştü. Ters yönde normal LRU zaten doğru
uzmanı tutuyordu: iki politikada da bir açılış ve 864 isabet. %5 süre
eşiği yalnız ilk örnekte 4/4 geçti. Ek top-2 kararının CUDA→host
senkronizasyonu saatin içindedir. Oturum açılışında pack doğrulaması da
süreye dahil; **SSD sütunu yalnız hizalı ağırlık istekleridir**, başlangıç
dosya taraması veya fiziksel NAND sayacı değildir. Süre kazancının
tamamını PCIe veya diske atfetmek doğru olmaz.

16 ayrı native süreç × 2 pozisyon = **32 çıktı**. Aynı girdide iki
politika ve tüm tekrarlar bit düzeyinde eşleşti; ayrı süreçte yoğun
açılmış W6 referansına göre en büyük mutlak fark **2,794×10⁻⁸**.
Eğitilmiş Mixtral'den gelen kısım **uzman kimlikleri**; ölçülen değerler
kontrollü gate, sabit aktivasyonlar ve önceden paketlenmiş Mistral-7B
FFN'lerine aittir. Bu medyanlar tam modelin token süresi, özgün BF16
kalitesi veya bütün isteklerin %47 hızlanacağı anlamına gelmez.

**Karar:** varsayılan politika değişmedi. Genel kazancı ölçmek için eksiksiz
top-2 kimlikleri olan, istekleri ayrılmış gerçek üretim izi gerekir.
Ayrıca mevcut tam-pack açılışıyla elde edilen süre farkını, istek üzerine
paket doğrulamasının süresine taşımadan önce onunla ayrı eşlenik kontrol
yapılmalı. Önceki [talep doğrulaması](MOE_DEMAND_OPEN.md) farklı cache
ve boyuttaydı. Bu iki sorudan biri diğerinin yerine geçmez.

### Ubuntu üzerinde yeniden üretim

Veri ve sonuç kökü: `/home/ilkergalipatak/harpq-guard-clock.StmrdF`.
`sources/` içinde dört kamuya açık dosya; göreli kaynak URL'leri baştaki
bağlantıda, tam SHA-256'ları `scripts/mixtral_wiki_bounds.py` içinde.
Girdi metinleri ve model ağırlıkları Git'e eklenmedi. Analiz protokolü
`8dc0923`, kaynak `ef0ed3c`, saatli deney `8a89952`. Yeni çıktı yolu kullan:

```sh
R=/home/ilkergalipatak/harpq-guard-clock.StmrdF
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$R/clock"
export PYTHONPATH=src:scripts OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
"$PY" scripts/mixtral_wiki_bounds.py "$R/sources" "$R/proof-replay.json"
"$PY" scripts/clock_mixtral_guard.py run "$R/proof-replay.json" \
  /home/ilkergalipatak/harpq-lazy.6CbcVf/packages \
  /home/ilkergalipatak/harpq-signal.UUfSZJ/mixtral-metadata \
  /home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda/native/cuda/libharpq_torch_projection.so \
  "$R/times-replay"
```

İz sonucu `proof.json` SHA-256:
`90659ef4e3810fa2a603e04961c32e5e1bd14d120db4ec3614b198d31e1ef5f1`.
Saat deneyi bu özeti çalışmadan önce doğrular.
Zamanlar ve sayısal denetim: `times/clock-audit.json`, SHA-256
`01164e0dacc621728314392e901b19fa93fc62f7e424bc8c8c118875531ebef8`.
Mac ve Ubuntu'da 559 Python testi geçti; Mac native testindeki platform
atlamaları CUDA kanıtı sayılmadı.
