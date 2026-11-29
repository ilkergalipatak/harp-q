# 29. token: blok 0 attention ve uzman katkılarının blok 1 rotasına etkisi

Takip: [uzman 6, uzman 2 ve karışım katsayılarını ayıran deney](MIXTRAL_TOKEN29_EXPERTS62.md).

**Sonuç:** Bu tokenda blok 1'de uzman 3'ün seçilmesine yol açan farkı,
blok 0 çıkışındaki **MoE katkısı** taşıyor. Fakat bundan W4 uzman
ağırlıklarının ilk neden olduğu sonucu çıkmıyor: iki yönlü yeniden
hesaplama, **blok 0 attention çıktısındaki farkın uzmanlar üzerinden
taşındığını** gösteriyor. Sürekli V/O-W6 ve V/O W6→W4 aynı ayrımı verdi.

| Blok 0'a müdahale | Blok 1: sürekli W6, top-2; marj | Blok 1: W6→W4, top-2; marj |
|---|---:|---:|
| Müdahale yok | [3,0]; +1,176 | [3,0]; +2,761 |
| Yalnız attention katkısı BF16; eski MoE çıktısı sabit | [3,0]; +1,035 | [3,0]; +2,350 |
| Yalnız MoE katkısı BF16; attention sabit | [2,0]; −2,997 | [2,0]; −3,279 |
| İki katkı da BF16 | [0,2]; −2,926 | [0,2]; −3,182 |
| BF16 attention → W4 MoE'yi yeniden çalıştır | [0,2]; −2,890 | [0,2]; −3,147 |
| Kuantize attention → BF16 MoE'yi yeniden çalıştır | [3,0]; +2,228 | [3,0]; +3,908 |

Marj = logit[3] − logit[2]. Pozitifse 3, negatifse 2 önde;
uzmanların gerçekten seçilip seçilmediği sekiz skorun top-2'sinden okunur.
[0,2] ile [2,0] farklı sıralar ama aynı uzman dosyalarıdır. İki katkının
özgün BF16 residual toplamalarını da koruyup elde edilen gerçek blok 0
çıktısıyla kontrol marjları −2,924 / −3,181 oldu (yine [0,2]); bu gerçek
çıktıyla önceki deneyin sekiz skoru birebir yeniden üretildi. Tüm model
BF16 olsaydı orijinal blok 1 rotası [2,0] idi.

**Blok 0'da seçilen uzmanlar değişmedi.** Doğal BF16 ve iki kuantize kolda,
ayrıca iki yönlü yeniden hesaplamada seçilen blok 0 uzmanları hep [6,2].
Değişen, bu çiftin ürettiği ağırlıklı vektör; tekil uzman çıkışı ile
karışım katsayılarının payları bu deneyde ayrılmadı. BF16'ya göre göreli
L2 farkı attention katkısında 0,206 / 0,277, MoE katkısında 1,626 / 2,021
(sürekli W6 / geçiş). Farklı vektörlerin referans normları da farklıdır;
bu oranlar tek başına bir kazanç katsayısı değildir.

**Sınır:** Sonuç tek bir seçilmiş token ve kendi 34 konumluk KV geçmişi
için geçerli. Attention sapmasının Q/K/V/O projeksiyonlarından mı, KV
geçmişinden mi geldiğini; uzman 6, uzman 2 ve karışım katsayılarının
katkılarını ya da model genelinde görülme sıklığını ölçmüyor.

## Deney tasarımı

[Bir önceki deney](MIXTRAL_TOKEN29_ROUTE.md), aynı tokenda blok 0 çıktısının
blok 1'de uzman seçimini değiştirdiğini gösterdi. Burada aynı WikiText-2
penceresi (başlangıç 40000, istek 1), aynı decode sıra numarası 29
(konum 34, token ID 28723) ve iki V/O politikası kullanılır.

Blok 0 çıktısı `(embedding + attention) + MoE` şeklindedir. Attention,
O projeksiyonu sonrasındaki gerçek vektördür; MoE, seçilen uzmanların
router katsayılarıyla toplanmış gerçek çıktısıdır. İkisi de toplamdan
önce alınır; yuvarlanmış residual'dan çıkarma yapılmaz. Aynı embedding ile
her iki katkı kuantize koldan, yalnız attention BF16'dan, yalnız MoE
BF16'dan ve ikisi BF16'dan olmak üzere dört hücre kurulur. BF16'ya
sabitleme, ilgili **vektörü** gerçek BF16 yürütmeden almayı ifade eder;
sadece ağırlık hassasiyetini değiştirmek değildir.

Her hücrede iki toplama FP32 ve decoder sırasındadır. Yeni blok 0 çıktısı
blok 1'e verilir. Blok 1'in ilgili politikadaki attention ağırlıkları ve
geçmiş 34 K/V konumu sabittir. Güncel tokenın Q/K/V'si, attention çıktısı,
normalizasyonu ve sekiz router skoru yeniden hesaplanır. Gözlenen sonuç
sıralı top-2 ve uzman 3'ün uzman 2'ye göre logit farkıdır; blok 1 uzmanları
çalıştırılmaz. İki katkı da BF16'dan gelse bile **blok 1 ve geçmiş KV o
kolun kuantize yolunda** kalır.

Kontroller:

- Doğal blok 0 çıktısı, router skorları, sıralı top-2 ve K/V her üç kolda
  arşivle birebir karşılaştırılır. Blok 1 doğal kuantize kolu ve gerçek
  BF16 blok 0 çıktısıyla tekrarı önceki deneyin skorlarını birebir üretmelidir.
- Tüm hücrelerde sekiz GPU logiti ve uzman sırası bağımsız FP64 norm/router
  hesabıyla karşılaştırılır. Ayrıca dört ana hücre için blok 0 terimlerini
  BF16'ya dönüştürüp iki toplamayı BF16'da yaparak duyarlılık sınanır.
- Sabit katkı değişimi ile nedensel yürütmeyi ayırmak için, W4 MoE'yi
  düzeltilmiş BF16 attention girdisinde, özgün BF16 MoE'yi de kuantize
  attention girdisinde yeniden çalıştır. Burada blok 0 rotası yeniden
  hesaplanır; BF16 MoE denetimi kendi BF16 girdi ve aritmetiğini kullanır.

## Doğrulama ve yeniden üretim

- WSL2, fiziksel GPU 0 / RTX 4090, sürücü 610.88, PyTorch 2.7.1+cu126,
  batch 1. Yeni shard indirilmedi; BF16 blok 0 ve embedding için yalnız
  zaten mevcut ilk shard doğrulandı. Native kollarda var olan blok 0 ve 1
  paketleri kullanıldı. Bu bir rota testi, hız ölçümü değil.
- İki ayrı GPU sürecinin JSON ve NPZ dosyaları byte düzeyinde aynı. Doğal
  blok 0 aktivasyonları, router ve K/V kontrolleri geçti. Blok 0 paketli
  MoE çağrılarında matrisler seçilen uzmanlarla eşleşti; blok 1'de uzman
  açılmadı. Mac ve WSL'de 610'ar taşınabilir test geçti.
- WSL: `~/harpq-wsl-preflight.LPsJWC/block0-29.4xyUKG/{run1,run2}/`.
  Mac: `build/block0-29-4xyUKG/`. JSON SHA-256
  `eaa126acd42361deea88476af81941a25502a7641307ac22706638be1c1401f4`;
  vektör SHA-256 `e39bcbe37a1914b16a2cb5b1f1d67f04e959cde6c686c94fd05117f3ade5b2c6`.

WSL proje kökünde [aynı ortam değişkenleriyle](MIXTRAL_TOKEN29.md#kanıt-ve-yeniden-üretim):

```sh
target=$(mktemp -d "$r/block0-29-repro.XXXXXX")
"$r/model-venv/bin/python" scripts/mixtral_token29_block0.py \
  --lib "$r/build/native/cuda/libharpq_torch_projection.so" \
  --meta "$r/first-shard-rebuild.KTswJZ/meta" --first "$r/assets/model-00001-of-00019.safetensors" \
  --base-package "$r/assets/package" --packs "$d/packs" --panel "$d/new-ids.npy" \
  --evidence "$d/evidence.sZbn4M" --prior "$r/route29.dhnzHq/run1" --out "$target/run"
```
