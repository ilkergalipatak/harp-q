# Mixtral blok 1: 29. tokenda hangi residual terimi rotayı değiştiriyor?

Takip: [blok 0 attention ve MoE katkılarını ayıran GPU deneyi](MIXTRAL_TOKEN29_BLOCK0.md).

**Ölçülen sonuç:** Bu tek tokenda, iki politikada da uzman 3'ü seçtiren
belirleyici terim **blok 0'dan gelen çıktı**. Bu terim kuantize yoldan
gelirken blok 1 attention katkısını BF16 referansıyla değiştirmek uzman
3'ü elemedi. Tersi müdahale uzman 3'ü iki kolda da eledi. Bu, **hatanın
blok 0 içinde nerede doğduğunu** veya etkisinin başka tokenlarda ne sıklıkta
görüldüğünü göstermez.

| Blok 1 router'ında kullanılan terimler | Sürekli V/O-W6: top-2; marj | V/O W6→W4: top-2; marj |
|---|---:|---:|
| İkisi de kuantize koldan | [3,0]; +1,176 | [3,0]; +2,761 |
| Yalnız blok 0 çıktısı BF16 | [2,0]; −2,873 | [0,2]; −2,844 |
| Yalnız blok 1 attention katkısı BF16 | [3,0]; +0,576 | [3,0]; +1,522 |
| İkisi de BF16 referansından | [2,0]; −2,961 | [2,0]; −2,961 |
| Ek kontrol: BF16 blok 0 çıktısıyla blok 1 attention'ı tekrar hesapla¹ | [0,2]; −2,924 | [0,2]; −3,181 |

¹ Burada BF16 yapılan değer **blok 0'ın çıkışı** (blok 1'in girdisi);
geçmiş K/V ve blok 1 attention projeksiyonları ilgili kuantize koldan.
Marj, uzman 3 eksi uzman 2 logiti. Pozitifse 3, negatifse 2 öndedir.
Tablodaki “BF16 referansından” terimin kaynağını belirtir; satırların
tamamında toplama, normalizasyon ve router FP32 ile çalışır.

**Sıra mı, farklı uzman mı?** Geçiş kolunda yalnız blok 0 düzeltilince
uzman 0 ve 2'nin FP32 skorları 1,366212 ve 1,358396: fark 0,007816.
Aynı müdahaleyi BF16 aritmetiğiyle değerlendirmek sıralamayı [2,0]
yaptı. Öteki hücrelerde sıralama değişmedi. Bütün hücrelerde **aynı iki
uzman** her iki aritmetikte de seçildi; buradaki sıra değişikliği farklı
uzman ağırlığı yüklenmesi anlamına gelmez.

**Yönün bağımsız kontrolü.** RMSNorm'un ortak böleni pozitif. Dolayısıyla
3−2 marjının işareti, iki terimin router doğrultusundaki katkılarının
toplamının işaretidir. Normalizasyon öncesi blok 0 / attention katkıları
BF16'da −0,09923 / −0,08372, sürekli W6'da +0,11855 / −0,05553,
geçişte +0,17996 / −0,03485. Yalnız blok 0 terimi işaret değiştirdi;
attention iki kuantize kolda da uzman 2 lehine kaldı fakat BF16'dan daha
zayıf. İki etkiyi birbirini dışlayan yüzdeler olarak yorumlamamak gerekir.

## Tasarım

[Önceki deney](MIXTRAL_TOKEN29.md) uzman 3'ün kuantize yoldaki aktivasyonu
aldığında sapmayı büyüttüğünü gösterdi. Burada **uzman çalıştırmadan** bir adım
geriye, blok 1'in uzman seçiminden hemen öncesine bakıyoruz. Tek konum:
WikiText-2 başlangıç 40000, istek 1, sıfır tabanlı konum 34 (decode 29),
token ID 28723. W6 veya W6→W4 etiketi yalnızca V/O hassasiyetini belirtir.

Gerçek blok 0 çıktısı `x`, blok 1'in O projeksiyonu sonrasındaki gerçek
attention çıktısı `a`. Seçim `gate(RMSNorm(x + a))` ile yapılır. Her kolun
önceki 34 K/V konumunu geri yükleyip `a`'yı doğrudan GPU'da al; BF16
attention'ı yuvarlanmış residual'dan çıkararak tahmin etme. Doğal kollarda
residual, normalize girdi, router logitleri, sıralı top-2 ve K/V arşivle
eşleşmedikçe karşılaştırma yapma.

- Dört hücre: iki terim de kuantize koldan; yalnız `x` BF16 referansından;
  yalnız `a` BF16 referansından; ikisi de BF16 referansından. Bu aşamada
  terimler donuktur: birini değiştirmek öbürünü yeniden hesaplatmaz.
- Aynı router ve RMSNorm parametreleriyle FP32 ortak aritmetik. Kontroller:
  tüm hücrelerde gerçek BF16 toplama/norm/gate aritmetiğiyle top-2; ayrıca
  FP64'te sekiz logitin bağımsız hesabı. Ölçütler sıralı top-2 ve
  `logit[3] − logit[2]`; marjın işareti ikisinin sırasını verir, tek başına
  sekiz uzmandan hangi ikisinin seçildiğini vermez.
- Ek müdahale: yalnız güncel tokenın blok 0 çıktısını BF16 ile değiştir,
  sonra attention'ı bu girdiden **yeniden hesapla**. Kuantize kolun attention
  ağırlıkları ve 34 konumluk KV geçmişi aynıdır; güncel K/V yeniden üretilir.
  Böylece blok 0'ın doğrudan residual etkisi ile değişen attention üzerinden
  taşınan etki birbirine karıştırılmaz. Geçmiş tokenlar veya tam model için
  bir BF16 tekrar yürütmesi değildir.

## Doğrulama ve yeniden üretim

- WSL2, fiziksel GPU 0 / RTX 4090, sürücü 610.88, PyTorch 2.7.1+cu126.
  Yeni shard yok; yalnız mevcut ilk iki shard'ın SHA-256'sı denetlendi.
  Native attention her geçişte Q/K/V/O'yu okudu; hiçbir uzman paketi
  açılmadı. Test zaman veya depolama bant genişliği ölçümü değildir.
- Üç doğal kol arşivi birebir üretti. İki bağımsız GPU sürecinin hem
  `result.json` hem `terms.npz` çıktıları byte düzeyinde aynı. GPU'daki
  tüm hücrelerin top-2 sırası bağımsız FP64 hesabıyla aynı; sekiz logit
  `atol=rtol=2e-5` içinde. Mac ve WSL'de 608'er taşınabilir test geçti.
- WSL kanıt dizini: `~/harpq-wsl-preflight.LPsJWC/route29.dhnzHq/{run1,run2}`;
  Mac kopyası: `build/route29-dhnzHq/`. JSON SHA-256:
  `41884d37ffcd3832e6039509f486df38e8eac74fd90b8e69fd78d8c78a983d38`.
  Vektör SHA-256: `6ca685bd23bf542363058da496da75a9d0e6e18a70d7ebb5169997181310dd0b`.

WSL proje kökünde [önceki deneyin ortam değişkenleriyle](MIXTRAL_TOKEN29.md#kanıt-ve-yeniden-üretim):

```sh
target=$(mktemp -d "$r/route29-repro.XXXXXX")
"$r/model-venv/bin/python" scripts/mixtral_token29_route.py \
  --lib "$r/build/native/cuda/libharpq_torch_projection.so" \
  --meta "$r/first-shard-rebuild.KTswJZ/meta" --first "$r/assets/model-00001-of-00019.safetensors" \
  --second "$r/depth-012.umUm6K/model-00002-of-00019.safetensors" \
  --packs "$d/packs" --panel "$d/new-ids.npy" --evidence "$d/evidence.sZbn4M" \
  --previous "$r/token29.czqcmD/run1" --out "$target/run"
```
