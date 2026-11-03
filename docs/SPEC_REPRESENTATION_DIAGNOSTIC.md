# C2 — Kod seviyeleri ve prefix hedefi için kontrollü tanı pilotu

Tarih: 2026-11-03. Durum: **DONDURULMUŞ SÖZLEŞME — uygulama tamamlandı.**
Sonuçlar `REPRESENTATION_DIAGNOSTIC.md` içindedir; aşağıdaki eşik ve kapsam değiştirilmedi.
Kullanıcının “Tamam devam et” yanıtı bu sınırlı tanı kapsamını onaylar. Teknik sıra ve
görevler `tasks/plan.md` / `tasks/todo.md` C2 bölümlerindedir; sonraki “Tamam devam et”
yanıtıyla birlikte onaylanmıştır. Aynı kapsam için yeniden onay beklenmez.
Bu belge uygulama veya yeni sonuç değildir. Tamamlanmış B1 kayıtları değiştirilmez.

## Amaç ve kapsam

Tek yetenek: p1/p2 kalite sorununun iki açıklamasını kontrollü yerel bir deneyle ayırmak:

1. Mevcut sıfır-noktasız, negatif olmayan ölçekli kod seviyelerinin asimetrisi.
2. İlk aşamaya düşük önem veren ortak p1/p2 eğitim hedefi.

Gerekçe: `REPRESENTATION_DIAGNOSIS.md`. B1 eğitim tanısında p2 pozitif/negatif ağırlık
hatası oranı yaklaşık 2,4–2,5; her örneklemde 154/154 matriste ortalama hata negatif.
Bu gözlem nedensel ispat değildir. Amaç yeni bir full-Hessian algoritmasını veya formatı
hemen devreye almak değil, sonraki araştırma tercihini ölçülebilir bir temele bağlamaktır.

**İlk aşama yalnız eğitim verisindeki katman çıktılarıdır.** Tam-model PPL, yeni validation/test
ölçümü, native kernel, model serving, MoE, yeni model indirme veya performans deneyi yoktur.
Olumlu yerel sonuç için ayrıca yeni bir tam-model sözleşmesi ve daha önce değerlendirilmemiş
validation/test konumları gerekir. Eski B1 konumları artık görülmüş veridir.

## Sabit örneklem ve dört koşul

Model, veri, tokenizer ve ortam B1 ile aynı sabit revision/lock dosyalarını kullanır.
Yalnız B1 kalibrasyon seed `20261103`: 128×512 = 65.536 train token'ından mevcut teacher
ikinci momentleri, kaynak/hash doğrulamasıyla yeniden kullanılır. Seed seçimi yeni sonuçlara
göre yapılmaz; bu pilot kalibrasyon varyansı veya genelleme deneyi değildir.

Önceden belirlenen 21 projeksiyon:

- Transformer blokları **0, 10, 21**; sıfır tabanlı, başlangıç/orta/son katman örneklemi.
- Her blokta `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- B1'in en kötü matrislerini seçmek veya sonuçları görünce örneklemi değiştirmek yasaktır.
- Diğer 133 projeksiyon hakkında bu pilotten sonuç çıkarılmaz.

| Koşul | Sayısal seviyeler | İlk aşama ağırlığı λ | Statü |
|---|---|---:|---|
| A05 | `{-2,-1,0,1}` | 0.05 | Mevcut B1/C1 kontrolü |
| A10 | `{-2,-1,0,1}` | 1.00 | Aynı seviyelerde hedef ablation'ı |
| S05 | `{-1.5,-0.5,0.5,1.5}` | 0.05 | Yalnız sayısal grid tanısı |
| S10 | `{-1.5,-0.5,0.5,1.5}` | 1.00 | Grid × hedef etkileşim tanısı |

Her koşul için yalnız ilk iki prefix incelenir:

```text
D_k = sum_i d_i * (w_i - Q_k,i)^2
d_i = m2_i / mean(m2) + 0.01
L_lambda = lambda * D_1 + D_2
```

Sıfır moment vektöründe mevcut uniform fallback korunur. Tile/group 128, negatif olmayan/sonlu
FP16 ölçekler, FP64 offline hedef hesabı, iki ölçek başlangıcı ve sekiz güncelleme sabittir.
İki başlangıcın ölçekleri mevcut legacy initializer'dan gelir; ikinci başlangıç aynı
toplamın 0.8/0.2 bölünmesidir. İkinci, dengeli grid için başlangıç kodları o gridde belirlenir.
Bu nedenle sonuçlar sabit bütçeli fit prosedürünün karşılaştırmasıdır; küresel optimum veya
yalnız temsil kapasitesinin kesin üst sınırı değildir. Yeni başlangıç/iterasyon/λ taraması yoktur.

A05 sayısal yolu mevcut `quantize_calibrated` ile kod/ölçek ve p1/p2 çözümlemesinde birebir
eşleşmelidir. Bu kontrol geçmeden deney geçerli sayılmaz. Diğer koşullarda da deterministik
kod seçimi, sonlu FP16 ölçek ve aynı kayıtlı-ölçek hedefi gerekir. Kayıtlı A05 artifact'leri
kontrol olarak korunur; yeni adaylarla birlikte üzerine yazılmaz.

İlk kapsamın solver politikası mevcut C1 ile aynıdır: her grubun en iyi kayıtlı ortak hedefi
ve p2 hedefi birlikte korunur; iki hedefin de izleri raporlanır. Genel yardımcıya geçirilen λ
kod seçimi, ölçek çözümü ve kabul hesabının tamamında aynı olmalıdır. S-grid fallback kodları
kendi seviyelerinden gelir; sıfır ağırlık grubu sıfır ölçekle tam sıfır üretebilmelidir.
Tam/çapraz covariance uydurması veya sequential compensation bu dört koşula eklenmez.

## Format sınırı

S05/S10 **v2 ile uyumlu değildir**; mevcut signed-int2 decoder farklı sayılar üretir.
Sayısal tanı dizileri `ProgressiveQuantizedMatrix`/v2 pack olarak yayınlanamaz ve mevcut
native kernel'e geçirilemez. Özel deney artifact'i grid kimliğini ve `diagnostic_only=true`
etiketini taşır. Mevcut format/decoder/default değişmez. Bu, bir üretim checkpoint biçimi değildir.

Her aşamada dört seviye bulunması aynı fiziksel depolama veya aynı kernel maliyeti demek
değildir. Yeni seviyelerin runtime desteği gerekirse ayrı format kararı, backward-compatibility
testleri ve CUDA uygulaması gerekir. Dengeli grid sıfır içermez; eski sıfır-seviyesi argümanıyla
prefix/residual hata monotonluğu iddia edilemez. Bu pilot üçüncü/dördüncü aşamaları değiştirmez.

## Ayrı train-probe verisi ve veri sızıntısı sınırı

Yeni veri indirilmez. Mevcut WikiText train tokenizasyonunda, B1 protokolündeki üç kalibrasyon
örnekleminin birleşimi ve C1'in ilk dört 512-token bloğu dışlanır. Kalan tam bloklardan
PCG64 seed **20261106** ile yerine koymadan 64 adet 512-token blok seçilir; ID'ler sıralanır.
Yeterli blok yoksa durulur; örneklem sessizce küçültülmez.

Bu 32.768 token sadece FP16 teacher girdi toplamak içindir. Seçili her projeksiyonda tüm
akıştan mevcut deterministik seçim kuralıyla **256** eşit aralıklı satır saklanır. Yerel
hata ölçümü 256 satır/projeksiyon üzerindedir; 32.768 satır hata ölçülmüş gibi raporlanmaz.
Teacher forward CUDA'da, batch1/context512, eager FP16, cache kapalı ve TF32 kapalı çalışır.

Bu bloklar optimizasyon için kullanılmaz. Protokol, token ID/hashleri, kaynak revision ve
dört koşulun tüm aday dosyaları probe-hata karşılaştırmasından önce dondurulur. Probe
sonuçlarından sonra aynı deney içinde yeniden fit, λ seçimi, erken başarı duruşu veya başka
bir seed yoktur. Bunlar araştırma tanısında kullanılacak yeni train-probe konumlarıdır;
bağımsız yayın test kümesi veya modelin pretraining sırasında görmediği veri sayılmazlar.

## Ölçümler ve önceden belirlenen karar

Her matris × dört koşul × iki prefix için şunlar kaydedilir:

- Tam girdi üzerinden göreli çıktı MSE: `mean((X(Q-W)^T)^2) / mean((XW^T)^2)`.
- Aynı 256 satırın diagonal tahmini ve tam/diagonal oranı; fit hedefi ayrıca tutulur.
- Ağırlık MSE, pozitif/negatif MSE, ortalama `(Q-W)`; bunlar model logits bias'ı değildir.
- Gerçekleşen kod çifti/tekil toplam sayısı, ölçek oranları ve endpoint kullanım oranları.
  Endpoint kullanımını, tek başına clamp edilmiş örnek sayısı diye adlandırma.
- A05'e eşleştirilmiş oranlar ve matrislerin tamamı; yalnız medyan veya en iyi örnekler değil.

Mevcut simetrik RTN4, grid-RTN4 ve aynı seed GPTQ4'ün sabit ağırlıkları, aynı probe girdileri
üzerinde yerel W4 referansı olarak raporlanır; yeniden kalibre edilmez. Bunlar p1 için
eşit-bit rakip değildir. Grid-RTN/GPTQ dosyaları B1 artifact setine göre doğrulanır.
B1 simetrik RTN ağırlıklarını ayrı kaydetmemiştir: aynı doğrulanmış orijinal ağırlıklar,
aynı `rtn4` işlemi ve FP16 replay dönüşümüyle deterministik olarak yeniden oluşturulup
probe öncesi dondurulur. Yeni fit/ayar araması yapılmaz.

Bir aday için `G_k`, 21 matrisin A05'e göre yerel çıktı MSE oranlarının geometrik ortalaması
olsun. **Araştırmaya devam sinyali**, şu üç koşulun birlikte sağlanmasıdır:

1. `G_1 <= 0.90` ve `G_2 <= 0.95`.
2. Her iki prefix'te de hiçbir matrisin oranı `1.05`'i aşmaz.
3. Bütün doğruluk, kapsama, hash ve kontrol-parite kapıları geçer.

Referans enerji veya A05 hata enerjisi sıfırsa ilgili oran tanımsız olarak kaydedilir ve
bu toplu kapı verilmez; matris atılarak olumlu karar çıkarılmaz. Sıfır-matris unit testleri
bu davranışı ayrıca doğrular. Eşikler yerel araştırma önceliği içindir; istatistiksel anlamlılık,
faydalı 2-bit dil modeli, PPL iyileşmesi veya %5 GPTQ yakınlığı kanıtı değildir.

Dört koşulun hepsi raporlanır. Yalnız p1'i iyileştirip p2'yi bozan aday başarılı sayılmaz.
Hiçbiri geçmezse sonuç olumsuz olarak korunur; yeni sweep başlatılmaz. S-grid geçerse bile
otomatik format/native değişikliği yapılmaz. Olumlu adayın tam-model sınaması ayrı onaylı
protokol ister; bu çalışmanın yeni test verisiyle nihai doğrulanması o kapsamda yapılacaktır.

## Altyapı, yapı ve komutlar

Mac: NumPy-only küçük deterministik referans/unit testler. Linux: mevcut kilitli venv,
RTX4090 teacher toplama ve gerçek matris tanısı. Yeni dependency, driver veya environment yok.
Bir seferde tek kalibrasyon işi ve tek matris/aday tutulur; tam aktivasyon geçmişi veya Hessian
matrisleri saklanmaz. NumPy/Mac süreleri NVIDIA throughput kanıtı olarak kullanılmaz.

Kaynak sınırları: özel tanı matematiği `src/harpq/` altında ayrı bir modül; optional model
orchestration `scripts/`; deterministik testler `tests/`; rapor `docs/`. Mevcut
`calibration.py`, `quantization.py`, native kaynak ve B1 runner varsayılanları değişmez.
Örnek mevcut kullanım stili:

```python
errors = projection_errors(weights, approximation, inputs)
```

Mevcut, çalışır doğrulama komutları:

```sh
# Mac, repository root
make test smoke golden-check PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
# Linux, yeni temiz kaynak checkout'unda
make test smoke golden-check PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python -m pip check
# Mevcut kanıt/ham pencere aritmetiği denetimi; yeni çıktı adı kullanır, C2 ölçümü değildir
PYTHONPATH=src /home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python scripts/summarize_w4.py \
  --results /home/ilkergalipatak/harpq-w4-baseline.jd5fYi \
  --artifacts /home/ilkergalipatak/harpq-w4-baseline.jd5fYi/artifact-set.json \
  --artifact-sha256 ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034 \
  --verify-payloads --output /home/ilkergalipatak/harpq-w4-baseline.jd5fYi/summary-c2-preflight.json
```

C2 komut yüzeyi `tasks/plan.md` içindedir. Hazırlama, CUDA teacher/probe toplama,
değerlendirme ve bağımsız özet araçları uygulanıp Linux'ta doğrulandı; kayıtlı komutlar rapordadır.
Yeni Linux çıktı kökü `mktemp -d` ile açılır; orijinal B1/P0/C1 kanıtına yazılmaz.

## Doğrulama ve tamamlanma

Testler önce başarısız örneklerle yazılır: bağımsız 16-kod exhaustive seçim; kontrol paritesi;
iki λ'nın tüm matematiğe tutarlı girişi; pozitif/negatif tek-işaret grupları; sıfır/rank-deficient
gruplar; FP16 overflow/rounding; edge padding; deterministik bağlar; eksik/yanlış matris;
bozuk hash; kalibrasyon/probe overlap; yanlış token/satır sayısı; bir kötü matrisin kapıyı
başarısız kılması; tanısal S-grid'in v2 runtime'a girmesinin reddedilmesi.

NumPy bağımsız küçük örnekleri ile CUDA teacher toplama/hook/row-count kanıtı ayrılır.
Mevcut 201 test/smoke/golden tabanı korunur; yeni test sayısı ancak çalıştırıldıktan sonra
raporlanır. Yeni native kernel olmadığı için yeni native throughput veya tam CTest başarısı
iddia edilmez. Yeni CUDA işi öncesi sürücü/donanım ve Linux CPU kapısı yeniden kontrol edilir.

Tamamlanma, 21 matrisin dört koşuluyla bütün yerel metriklerin doğrulanması ve olumlu/olumsuz
kararın kaydıdır; koşulsuz kalite kazanımı değildir. Kaynak, model/data/token/aday/probe
hashleri ve yeniden çalıştırma komutları tutulur. Bağımsız özet bütün koşulları zorunlu kılar.

## Yetki ve sınırlar

- Her zaman: deterministik seçim, bütün koşulları koruma, salt okunur eski kanıt, temiz
  ayrı kaynak/çıktı kökü, küçük kanıt arşivi ve açık backend/bit/örnek sayısı etiketleri.
- Önce sor: daha fazla seed/matris/λ, format veya codebook'un runtime'a
  alınması, full-Hessian/rotation/compensation, tam-model PPL, yeni model/veri/bağımlılık,
  default etkinleştirme, push/merge veya yayın.
- Asla: S-grid'i v2 diye kaydetme, eski held-out veride tuning, kötü matris/koşul atlama,
  yerel MSE'yi PPL/throughput/yenilik sonucu sayma, weights/secrets/packs/tam aktivasyonları
  Git'e ekleme, aktif KV'yi SSD'ye taşıma, kullanıcı AGENTS.md veya kongre metnini değiştirme.

**21 matris / dört sabit koşul / yalnız yerel train-probe tanısı** kapsamı onaylıdır.
Uygulama sırası ve görev listesi de onaylıdır; kapsam yeniden oylanmaz.
Mevcut çalışan formatı korumak ile alternatif sayısal seviyeleri araştırmak ayrı tutulur.
Tasarım onayı, henüz yazılmamış bir v3 formatını veya tam-model pilotunu onaylamaz.
