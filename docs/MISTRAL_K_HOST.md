# RAM’deki ağırlığı taşımak yerine aktivasyonu taşımak

Mistral-7B-v0.1’de önceki [PCIe deneyinin](MISTRAL_K_TRANSFER.md)
sorusu: her tokenda GPU’ya giden 2,831 GB’yi azaltmak, kullanıcıya
tokenın daha erken gelmesi için yeterli mi? Bu deney yeni bir ağırlık
kuantizerini değil, **aynı doğrulanmış Q4_K/Q6_K paketlerinin nerede
çarpıldığını** sınar.

## Yerleşim ve ölçüm

İlk forward değiştirilmedi. 224 projeksiyon, ihtiyaç sırasıyla diskten
okunup doğrulandıktan sonra mevcut sıkıştırılmış RAM/GPU slotlarına
yerleşiyor. Decode sırasında yalnız RAM’de gerçekten bulunan gate/up/down
projeksiyonlarında C++ çekirdeği çalışıyor. 55 çağrı/token; diğer 169
projeksiyon GPU’da. CPU sekiz iş parçacığıyla, başına bir satır için
geçici alanda, mevcut bit düzlemlerinden ggml bloğunu kuruyor. İkinci
bir tam ağırlık kopyası veya kalıcı yoğun matris yok. Girdi ve sonuç
FP32 olarak aktarılıyor; 32 bloğun aktif KV’si GPU’dan ayrılmıyor.
RAM’de olmayan residual yaratılmıyor; iki tipin beş geçerli öneki
orijinal GGML baytlarını çözen bağımsız testle karşılaştırıldı.

Fiziksel RTX 4090 GPU 0, AMD Threadripper PRO 9955WX (16 çekirdek),
WSL2 Linux 6.6.87.2, ext4, sürücü 610.88, PyTorch 2.7.1+cu126,
TF32 kapalı. CUDA K çekirdeği sm_89 ve öncekiyle aynı. CPU: g++ 15.2.0,
`-O3 -march=native -fopenmp`; llama.cpp b6000, ggml commit
`4762ad7316dcdec20016ab5985fb46a27902204d`. Ayrı süreç ve cgroup/istek,
4 GiB host, sıfır swap. Aynı özel paket dosyaları her istekten önce guest
sayfa önbelleğinden düşürülüp `mincore` ile kontrol edildi. Kaynak
safetensors, GGUF ve geçmiş skorlar istemciye görünmez. İki mevcut
geliştirme isteği (WikiText train satır 0 ortak, Shakespeare satır 2
serbest geçmiş), batch 1, 16 token prefill + 7 sıcak decode, ek ısınma
yok. Tokenın stdout’tan üst sürece varış saati; her kol iki ters sıra,
4 istek × 7 aralık. Her skorda tolerans 0,002 + 0,002 × |referans|;
aynı seçimler, dört çiftin de hızlanması ve toplam sıcak ortalamada en az
%10 düşüş. Kalite değişse bile o kolun hızını rapordan çıkarmıyoruz.

## İlk karşılaştırma: aynı tokenlar, farklı skorlar

| Aynı seri, 4 GiB | Ort. / p50 / p95 (ms) | İlk token (s) | En büyük skor farkı | Karar |
|---|---:|---:|---:|---|
| GPU, eski iki tampon | 361 / 325 / 580 | 12,78 | 0 | Kontrol |
| RAM FFN, FP32 aktivasyonla çarpım | 404 / 426 / 566 | 12,50 | 0,0000134 | Skorlar geçti; dört çiftte de daha yavaş |
| RAM FFN, Q8 aktivasyonla çarpım | 290 / 239 / 474 | 12,61 | 0,24617 | Dört çiftte daha hızlı; skorlar geçmedi |

Her iki CPU kolunda sıcak ağırlık H2D **2.831.155.200 → 772.276.224 B/token**.
Ek FFN aktivasyonu 1.925.120 B D2H ve 2.129.920 B H2D. Bunlar projeksiyon
sayaçlarıdır; cihazın bütün PCIe trafiği değildir. Sıcak model dosyası
ve süreç `read_bytes` artışı üçünde de sıfır; bu bütçede CPU’ya geçiş
SSD’den ek kazanç sağlamıyor. İlk seride bütün 32.000 skorun kontrolünde
FP32’de tolerans dışı sıfır, Q8’de tekrarlı 32 konum × 32.000 skor içinde
673.278 tolerans dışı; her ikisinde de greedy token dizileri aynı.
Q8 aktivasyonu ağırlığın hassasiyetini değiştirmiyor.

55 host çağrısının toplamı, sıcak token başına ortalama D2H beklemesi /
CPU hesabı / sonuç gönderimi: FP32 **44,30 / 126,82 / 19,56 ms**, Q8
**30,71 / 48,53 / 11,61 ms**. Bunlar Python sınırları arasındaki duvar
süreleri; özellikle ilk kopya önceki GPU işini bekleyebilir. Salt PCIe
DMA süresi veya bütün istemci gecikmesinin ayrıştırması değildir.

## Düzeltme: tek ağırlık satırı, iki aktivasyon terimi

Her 256 FP32 girdi değeri için önce Q8 kodunu, sonra girişten bu kodun
açılmış değerini çıkarıp **kalan hatanın** Q8 kodunu hesapladık. Aynı
ağırlık satırı geçici alanda bir kez kurulur. İki ggml dot sonucunu
toplarız. Bu ikinci terim SSD’den gelen ek bir ağırlık aşaması değil;
isteğe özgü küçük bir CPU aktivasyonudur. Ayrı dizin, yeni ikili,
aynı iki istek, taze eski-GPU kontrolleri; ilk seriden en iyi süreleri
seçip bunlarla karşılaştırmadık. Aynı başarı ölçütü.

| İkinci seri, 4 GiB | Ort. / p50 / p95 (ms) | İlk token (s) | En yüksek cgroup (B) |
|---|---:|---:|---:|
| GPU, iki tampon | 356,65 / 325,34 / 581,20 | 12,70 | 4.203.307.008 |
| RAM FFN, Q8 + Q8 artık | **287,02 / 241,69 / 476,48** | 12,56 | 4.205.948.928 |

Dört eşleştirme sırasıyla %20,33 / %17,50 / %20,83 / %19,38 daha hızlı;
toplu **%19,52**. Tüm istekler sekiz seçimle bitti. En büyük mutlak skor
farkı **0,00088215**; tolerans dışı sıfır, seçim değişimi sıfır. Dosya,
ağırlık ve aktivasyon faturaları ilk serideki CPU koluyla aynı. Sıcak
token başına 55 çağrı için CPU çarpımı 50,15 ms, bloklayan girdi kopyası
28,66 ms, sonuç gönderimi 10,26 ms. Her iki kolda canlı PyTorch CUDA
zirvesi 1.891.073.024 B. Uygulama düzeyinde **nümerik ve gecikme eşiği
birlikte geçti**; serbest üretimde gördüğümüz iki tekrar aynı isteme ait,
yeni örnek sayılmaz.

**Sınır:** Önceki çalışmada aynı isteklerde hibrit llama.cpp 56,09 ms
ölçülmüştü; bu seride yeniden eşleştirilmiş dış kontrol yok. 287 ms’nin
56 ms’yi yendiği, 2 GiB’de çalışmanın hızlandığı veya toplam VRAM’lerin
eşit olduğu söylenemez. Eski native Ubuntu SSH yoklaması zaman aşımına
uğradı. CPU yolu yalnız deney seçeneği, varsayılan değil. Yeni veriyle
genelleme, dil kalitesi ve [resmî geçiş](CROSS_FAMILY_DECISION.md) açık.

## Sonraki darboğaz için ayrı ölçüm

Çıkış başlığı hâlâ GPU’da 128’er satırlık **250** grubu açıp çarpıyor.
Diğer model katmanlarını çalıştırmadan gerçek, doğrulanmış Q6_K
`output.weight` ölçüldü (üç düzlem, 107.520.000 B gövde). Sentetik 4.096
elemanlı FP32 girdi, 32.000 gerçek skor, aynı ağırlık ve her çiftte aynı
girdi; iki ısınma çifti ve sırayı değiştirerek sekiz ölçüm çifti. GPU
senkronize host saati, skorların geri alınması saat dışında. Grup açma
medyanı **82,072 ms**, doğrudan K-GEMV **0,423 ms**; on vektörde
argmax aynı, en büyük fark 0,000000239. **82 ms’yi model sonucundan
çıkarmıyoruz**: bu henüz uçtan uca hızlanma değil.

Sıradaki karar: tek-token çıkışında aynı tam sözlük için bu çekirdeği
kullan; 16-token prefill’i, lookup’ı ve KV’yi değişmeden bırak. Önce
aynı CPU yerleşimini iki çıkış yolunda eşleştirerek katkısını ayır.
CPU yolu üzerinde seçilmemiş istemlerde ve 2/4 GiB’de skor, her isteğin
gecikmesi, gerçek dosya ve aktivasyon baytları tutmadan sürümü ilerletme.
Başka Transformer veya MoE indirmek için bu sonuç tek başına yeterli değil.

## Kanıt ve yeniden üretim

WSL birinci seri `$r/khost.WOxUpQ`, ikinci `$r/khost-residual.k8RFej`;
her dizindeki `src` o serinin kaynak anlık görüntüsüdür. Derleyici
komutu (ilk seride yalnız ggml/include gerekir), taşınan dosya yalnız
C++ kodudur; ggml’nin hem kaynak hem derlenmiş dağıtımı mevcut:

```sh
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared \
  -I"$b/llama/ggml/include" -I"$b/llama/ggml/src" native/benchmarks/k_host_dot.cpp \
  -L"$b/llama-build/bin" -lggml-cpu -lggml-base -o "$study/host.so"
```

`launch_k_host.py --help` gerçek saat çalıştırıcısı. İkinci seride
`--correction`. ggml CPU ve base kütüphanelerinin SHA-256’sı sırasıyla
`4ef3d8197676b8ff29843ac63cd47299cb360f07e9fd30fb8dbd38f9de4e31f7`
ve `456295990f954ebece84ea651d47bec46eb2e13d01f397d921ec3c9897edd490`.
Mac’te sadece ham kayıtlardan:

```sh
export PYTHONPATH=src:scripts
x=build/ktransfer-RIqH5J
q=build/krequests-qsSTeu
m=build/kanchor-Zb7skB/packs/manifest.json
python scripts/audit_k_host.py build/khost-WOxUpQ "$x" "$q" "$m" \
  968c267ee55df64ac1be145fa302efbed173042edaa0ed1eaa909fa3ae9107c7
python scripts/audit_k_host.py build/khost-residual-k8RFej "$x" "$q" "$m" \
  d6d52f8c1e0cd06bd35d7a759730bfc7576b0dc23233edec98b5c160a76d2076 --correction
```

Mac ve WSL yeniden denetim sonuçları bayt bayt aynı: ilk seri
`9f2fd4045c5086f8ca30c566215d8d5d9014a626cc399d2359777aae5f4e9d74`,
düzeltme `952d4ac3df902496890f282099001dac9030af99ee1e5319a88959497c5661e4`.
`measure_k_head.py` ayrı GPU ölçümü; ham kayıt SHA-256
`193bd3fb15e784c2daf28faea6d7287ba98ae668e50d72c103631cfc05a3113c`.
WSL 745 Python testi geçti. Mac 733 geçti, 12 gerekçeli platform atlaması;
CTest 13 geçti, 20 platform atlaması. Ne model ne ham sonuç Git’e kondu.
