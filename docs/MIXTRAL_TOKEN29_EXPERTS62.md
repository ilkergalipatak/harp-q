# Blok 0'da uzman 6, uzman 2 ve karışım katsayıları: 29. token

Takip: [24 yeni metinde, 768 konumluk ön kayıtlı test](MIXTRAL_E6_HOLDOUT.md).

**Sonuç:** Bu konumda iki V/O politikasında da blok 1'de uzman 3'ün
seçimde kalıp kalmamasını blok 0'daki **uzman 6'nın ağırlıklandırılmamış
çıktısı** belirledi. Uzman 6 kuantize yoldan gelince bütün hücrelerde
uzman 3 birinci; BF16 yoldan gelince hiçbir hücrede ilk ikide değil.
Bu, sekiz müdahale içinde gerekli ve yeterli ayrımdır; uzman 6'nın yalnız
ağırlık hatasına veya modelin bütün tokenlarına genellenemez.

| BF16 kaynağından alınan bileşenler | Sürekli V/O-W6: blok 1 top-2; marj | V/O W6→W4: blok 1 top-2; marj |
|---|---:|---:|
| Hiçbiri | [3,0]; +1,176 | [3,0]; +2,761 |
| Yalnız uzman 6 | [2,0]; −3,146 | [0,2]; −3,455 |
| Yalnız uzman 2 | [3,0]; +1,142 | [3,0]; +2,725 |
| Yalnız katsayı çifti | [3,0]; +0,584 | [3,0]; +1,783 |
| Uzman 6 ve uzman 2 | [2,0]; −3,146 | [0,2]; −3,470 |
| Uzman 6 ve katsayılar | [0,2]; −2,992 | [0,2]; −3,225 |
| Uzman 2 ve katsayılar | [3,2]; +0,523 | [3,0]; +1,648 |
| Üçü de | [2,0]; −2,996 | [2,0]; −3,279 |

Marj = logit[3] − logit[2]. Pozitif marj, 3'ün 2'den önde olduğunu
gösterir; 2'nin ilk ikiden çıktığını göstermez. Sürekli W6'da uzman 2 ve katsayıları birlikte
düzeltince uzman 2, 0'ın yerini aldı; 3 hâlâ birinciydi. [0,2] ile
[2,0] ise aynı iki uzman dosyasını gerektirir. Karışım aritmetiğini BF16'ya
çeviren hassasiyet kontrolünde 16 hücrenin hiçbirinin sıralı top-2'si değişmedi.

### Katsayı ile uzman vektörünü ayırmak niçin önemli?

BF16 yolunda uzman 6'nın normalize katsayısı 0,70902 (uzman 2: 0,29098).
BF16'ya çevrilince gerçekten kullanılan çift [0,7109375; 0,291015625];
son basamağın yuvarlanması yüzünden toplam tam 1 değil, yeniden normalize
edilmedi. Kuantize yolda aynı [6,2] kimliklerine verilen çift sürekli
W6'da [0,85181; 0,14819], geçişte [0,91636; 0,08364]. Katsayıları
düzeltmek başlangıç marjını her iki kolda da küçülttü, ancak tek başına
rotayı değiştirmedi.

Diğer iki faktörün dört eşleştirilmiş durumu boyunca yalnız uzman 6
düzeltilince 3−2 marjı sürekli W6'da **3,52–4,32**, geçişte **4,93–6,22**
logit azaldı. Uzman 6 ham vektörünün BF16'ya göre göreli L2 farkı
1,519 / 1,765, uzman 2'ninki 0,323 / 0,365. Bunlar farklı referanslara
göre vektör farklarıdır; nedensel sonuç normlardan değil yukarıdaki
müdahalelerden gelir. Bir önceki çalışmada aynı W4 uzmanlarını düzeltilmiş
attention girdisiyle çalıştırmak da uzman 3'ü elemişti: buradaki sonuç
BF16 uzman 6 **ağırlıklarına** geçilmesini gerektirmiyor.

## Soru ve karşılaştırma

[Önceki müdahalede](MIXTRAL_TOKEN29_BLOCK0.md) blok 0'da seçilen uzmanlar
hep [6,2] idi. Burada uzman çıktısı **karışım uygulanmadan önceki** FFN
vektörüdür; katsayılar ise bu token için seçilmiş iki uzmanın normalize
router ağırlıklarıdır (FFN matrisleri değil). Uzman 6 çıktısı, uzman 2
çıktısı ve katsayı çifti bağımsız olarak kendi doğal kuantize veya özgün
BF16 koşularından alınır. Katsayılar birlikte değiştirilir; bir sıralama
ya da uzman kimliği değişikliği yapılmaz.

Blok 0 residual'ı (aynı embedding + ilgili politikanın attention çıktısı)
sekiz hücrede de sabittir. Blok 1'in önceki 34 K/V konumu ve kullanılan
ağırlıklar da hücreler boyunca sabittir. Her hücrede yeni blok 0 çıktısıyla
blok 1'in güncel K/V'si, attention'ı, normu ve sekiz router skoru GPU 0'da
tekrar hesaplanır. Blok 1 uzmanları çalıştırılmaz. Ana hesap FP32'dir;
BF16'dan alınan katsayılar kaynak MoE'nin gerçekte uyguladığı, dtype
dönüşümünden **sonraki** sayılardır. Ek kontrolde iki çarpım ve toplam
BF16'da yapılır; sonraki residual toplamı ve blok 1 aynı FP32 yolundadır.

Tek konum: WikiText-2, başlangıç 40000, istek 1, sıfır tabanlı konum 34
(decode 29), token ID 28723. Sürekli W6 ve W6→W4 yalnız V/O politikalarıdır;
iki kuantize kolda da uzmanlar W4. Bu deney aktivasyon naklidir: bir uzmanı
dağıtımda daha çok bitle saklamanın aynı etkiyi vereceğini test etmez.

## Kanıt ve yeniden üretim

WSL2 fiziksel GPU 0 / RTX 4090, sürücü 610.88, PyTorch 2.7.1+cu126.
Yeni shard yok. İlk shard'ın SHA-256'sı doğrulandı; BF16 referansında
yalnız gerekli iki uzmanın FFN ağırlıkları, router, norm ve ilgili
embedding'ler kullanıldı. Önceki dondurulmuş attention vektörleri hash ile
bağlı. Paketli yolda sadece [6,2] uzmanlarının beklenen matris çağrıları
gerçekleşti. Doğal blok 0 MoE toplamı, hidden ve router logitleri, doğal
blok 1 çıkış skorları ve önceki BF16-MoE müdahale ucu özgün aritmetiklerinde
birebir eşleşti. Her hücrenin sekiz router logiti ayrıca FP64 hesapla
denetlendi. İki bağımsız GPU koşusunun dosyaları byte düzeyinde aynı;
Mac ve WSL'de 611'er taşınabilir test geçti. Bu bir hız ölçümü değil.

- WSL: `~/harpq-wsl-preflight.LPsJWC/experts62.EiGbxh/{run1,run2}/`.
  Mac: `build/experts62-EiGbxh/`.
- Sonuç SHA-256: `ed326e5128f8ddc24247e0cbca70af4cffefc2647eee17eb37ed402b87a39209`.
  Ham vektör SHA-256: `9772bfbf5f4132a8b8f096dd875c976e8f7a8d6773dd2124dc46866f4aa6a029`.

[Aynı WSL ortamında](MIXTRAL_TOKEN29.md#kanıt-ve-yeniden-üretim), proje kökünden:

```sh
target=$(mktemp -d "$r/experts62-repro.XXXXXX")
"$r/model-venv/bin/python" scripts/mixtral_token29_experts62.py \
  --lib "$r/build/native/cuda/libharpq_torch_projection.so" \
  --meta "$r/first-shard-rebuild.KTswJZ/meta" --first "$r/assets/model-00001-of-00019.safetensors" \
  --base-package "$r/assets/package" --packs "$d/packs" --panel "$d/new-ids.npy" \
  --evidence "$d/evidence.sZbn4M" --prior "$r/block0-29.4xyUKG/run1" --out "$target/run"
```
