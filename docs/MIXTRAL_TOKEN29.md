# Mixtral: 29. decode tokenında uzman seçimi mi, uzman ağırlığı mı?

Takip deneyi: [blok 0 çıktısı ile blok 1 attention katkısının ayrılması](MIXTRAL_TOKEN29_ROUTE.md).

**Sonuç:** Bu tokenda büyük sapmayı gidermek için uzman ağırlıklarını
BF16 yapmak gerekmedi. Aynı aktivasyonda yalnız uzman 3 yerine uzman 2'yi
çalıştırmak iki kolda da göreli hatayı %99,7'den fazla düşürdü. Tersine,
uzman 3 seçiliyken FFN ağırlıklarını özgün BF16 değerlere döndürmek hatayı artırdı.

| Sabit blok 1 girdisindeki müdahale | Sürekli V/O-W6: göreli L2 | V/O W6→W4: göreli L2 |
|---|---:|---:|
| Müdahale yok: [3,0], W4 uzmanlar | 208,5904 | 442,3419 |
| Yalnız BF16 seçimi: [2,0], W4 uzmanlar | 0,5435 | 0,7317 |
| Yalnız BF16 uzman ağırlıkları: [3,0] | 225,7691 | 479,1094 |
| Seçim ve ağırlıklar birlikte BF16: [2,0] | 0,5440 | 0,7373 |

Referans çıktının L2 normu 5,6916. Tablodaki sayılar yüzde değil, boyutsuz
**hata oranı**. Örneğin 0,5435 hâlâ referans normunun %54,35'i kadar sapma
demektir. Yalnız seçim değişince iki çıkışın normu 1191,53 / 2521,95'ten
5,08 / 5,05'e indi; normun düzelmesi vektörün BF16'yla eşit olduğu anlamına gelmez.

### Büyük aktivasyon nerede oluştu?

Karışım öncesinde uzman 3'ün W4 çıkış normları **1600,63 / 2824,52**;
aynı iki girdide özgün BF16 ağırlıklarıyla **1732,05 / 3058,94**. Uzman
2'nin W4 çıkışları ise **2,73 / 3,45**. Uzman 3'e verilen karışım payları
%74,27 / %89,22. Aynı uzman 3'ü **temiz BF16 aktivasyonunda** zorladığımızda
çıkış normu W4 ağırlıklarla 9,86; BF16 ağırlıklarla 11,86 oldu. Dolayısıyla
bu örnekte uzman 3 tek başına da, W4 FFN ağırlıkları tek başına da yeterli
açıklama değil: sapmış aktivasyonun bu uzmana yönlendirilmesi belirleyici.
Blok 1'e girişte, uzman seçilmeden önce bile iki kolun BF16'ya göre göreli
L2'si 1,173 / 1,462. Hatanın **ilk** kez hangi projeksiyonda oluştuğu
bu deneyden çıkmaz.

Katsayı kontrolü de aynı yönü verdi. [2,0] seçilip W4 uzmanlar korununca
iki hata kendi logitlerinden yeniden ağırlıklandırmada 0,5651 / 0,8620;
BF16 referans katsayılarında 0,5548 / 0,7644. BF16 girdisi, BF16 seçimi
ve FP32'ye açılmış BF16 ağırlıkları kontrolünün gerçek BF16 yürütmeye göre
hatası 0,00232. İki düzeltmenin ortak etkisi toplamsal bir paylaştırma
değildir. Buradaki tek token, dağıtımda BF16 rotasını bilebileceğimizi
veya bütün modelde bu tür sapmaların yaygın olduğunu göstermez.

## Deney tasarımı

[Beş bloklu deneyde](MIXTRAL_DEPTH5.md) aykırı olduğu görüldükten sonra
seçilen **tek** WikiText-2 konumu: başlangıç 40000, altı prefill, decode sıra
numarası 29 (sıfır tabanlı dizi konumu 34), decoder blok indeksi 1. Önceden
görülen fark: BF16 uzmanları [2,0], iki HARP-Q kolu [3,0]. Sürekli W6 veya
W6→W4 **yalnız V/O projeksiyonlarını** ifade eder. İki kolda da Q/K ve
uzmanlar W4; gate özgün BF16 değerlerini FP32 olarak kullanır.

1. Önce üç arşivden (BF16, sürekli W6, geçiş) kendi blok 0 çıktısını ve
   önceki 34 konumun blok 1 K/V tensörlerini geri yükle. Orijinal GPU yolunda
   tek bir tokenı yürüt; hidden/router/K/V ve sıralı top-2'yi arşivle karşılaştır.
2. Her kolun attention sonrasındaki residual vektörünü ve uzmanlara giren
   RMSNorm çıktısını bir kez dondur. Aynı kolun dört hücresinde de bu iki
   vektör **birebir aynı** kalsın. İki farklı kolun girişlerinin aynı olması
   beklenmez; aralarındaki farkı müdahale olarak yorumlama.
3. İki faktörü çaprazla: uzman kimlikleri [3,0] / [2,0]; üç FFN matrisinin
   değerleri W4 / özgün BF16. Birincil analizde seçimin etkisini karışım
   şiddetinden ayırmak için aynı iki sıra katsayısını koru; yalnız ilk
   sıradaki uzman kimliği değişir. Her hücrede FFN ve toplama FP32, TF32
   kapalı. BF16 değerlerini FP32'ye açmak yeni bir kuantizasyon değildir.
4. Referans, gerçek BF16 blok çıktısı. Hata = ‖y−yref‖₂/‖yref‖₂.
   Uzman 2'ye geçişi ayrıca (a) o kolun kendi logitlerinden [2,0] için yeniden
   normalleştirilmiş katsayılarla ve (b) BF16 kaydının iki katsayısıyla tekrarla.
   Sayısal kontrol: BF16 girdisi üzerinde de aynı dört hücre; ayrıca normal
   kuantize hücre arşivlenmiş paketli sonucu yeniden üretmeli.

Bu bir neden ayırma deneyi; BF16 seçimini önceden bilen bir dağıtım politikası
veya hız, model kalitesi, perplexity ya da veri kümesi sıklığı ölçümü değil.

## Kanıt ve yeniden üretim

Yeni shard indirilmedi. Kaynak BF16 kontrolü için yalnız mevcut shard 1 ve
2'nin tamamının SHA-256'sı doğrulandı; gerçek paketli kontrolde yerel blok 1
paketi kullanıldı. Üç doğal kolun hidden/router/K/V değerlerinde arşivle
maksimum mutlak fark sıfır; top-2 aynı. Bağımsız yoğun W4 hesap ile paketli
çıktının en büyük bileşen farkı 0,000123'ten küçük. GPU'daki dört hücre
CPU'da tekil uzman vektörlerinden yeniden toplandı; değerler birebir aynı.

- WSL2, fiziksel GPU 0 / RTX 4090, sürücü 610.88, PyTorch 2.7.1+cu126,
  Transformers 4.51.3. Batch 1, token ID 28723. İki bağımsız süreçte
  üç NPZ ve JSON dosyaları birebir aynı; süre/bant genişliği ölçülmedi.
- WSL: `~/harpq-wsl-preflight.LPsJWC/token29.czqcmD/{run1,run2}/`.
  Mac: `build/mixtral-token29-czqcmD/`. Sonuç JSON SHA-256:
  `30d0ff906cf77df84b98f09d8c6ebb016979af50875abccd2093d04ae467f037`.
  Doğal rotayı arşive bağlayan kaynak rapor özetleri JSON içinde.
- Mac ve WSL'de 606'şar taşınabilir test geçti. Mac CPU-only native kontrolde
  13 test geçti, 20 platforma özgü test açıkça atlandı; GPU kanıtı Mac'ten değil.

Önceki kanıtı değiştirmeden yeniden çalıştırmak için WSL'deki proje kökünde:

```sh
r="$HOME/harpq-wsl-preflight.LPsJWC"
d="$r/depth-04.mfd6TV"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" PYTHONPATH=src:scripts
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TMPDIR="$r/scratch-ext4"
target=$(mktemp -d "$r/token29-repro.XXXXXX")
"$r/model-venv/bin/python" scripts/mixtral_token29.py \
  --lib "$r/build/native/cuda/libharpq_torch_projection.so" \
  --meta "$r/first-shard-rebuild.KTswJZ/meta" --first "$r/assets/model-00001-of-00019.safetensors" \
  --second "$r/depth-012.umUm6K/model-00002-of-00019.safetensors" \
  --packs "$d/packs" --panel "$d/new-ids.npy" --evidence "$d/evidence.sZbn4M" --out "$target/run"
```
