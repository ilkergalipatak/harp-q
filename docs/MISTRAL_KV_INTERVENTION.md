# Mistral-7B: başlangıç KV geçmişini ayırma

Ölçüm öncesi protokol. Önceki [prompt deneyinde](MISTRAL_CAUSAL_SIGNAL.md)
yalnız ilk sekiz konumu değiştirmek sonraki kaybı artırdı. Aynı 32 WikiText
train-fit penceresinde, aynı 3.840 hedefi kullanarak **bu farkı açıklıyoruz**;
bunlar yeni test verileri değildir. Yeni checkpoint indirmesi yok.

- A: ilk sekiz konum W4. B: yalnız bu sekiz konumda, blok 0 ve 1'in
  Q/K/V/O projeksiyonları W6, gerisi W4. İki gerçek KV geçmişini GPU'da üret.
- Aynı 120 suffix girdisini W4 ile yürüt. Her katmanda A'dan K ve V,
  B'den yalnız K, yalnız V, ikisi; ayrıca B'den ikisini yalnız 0–1
  veya yalnız 2–31 katmanlarında al. Etkileşimleri NLL ölçeğinde raporla.
  Bu dört hibrit geçmiş tanısaldır; üretimde iki prompt hesaplamayı önermiyoruz.
- İki saf geçmiş, önceki tek geçişli çalışmanın ilgili **bütün** suffix
  logitlerine uymalı (rtol=atol=0,002); argmax farklarının sayısını ver.
  Her kolun GPU kaybını CPU FP64 ile doğrula (rtol=atol=0,00002).
- Ek uygulanabilir kontrol: aynı sekiz projeksiyonun üçüncü aşamasını aynı
  sekiz adım boyunca ama 8–15 konumlarında iste; diğer her şey W4. İlk
  sekizde W6 olan politika ile aynı toplam paketleri ister. W4'ten kötü
  bir politikayı geçmek tek başına kazanım değildir. Varsayılanı değiştirme.
- JIT kontrolü: ilk fit penceresinin aynı 16 girdisi, ayrı soğuk oturumlarda
  erken/geç zamanlama. Gerçek SSD, RAM, H2D sayaçları ve tüm logit/argmax'lar
  (rtol=atol=0,002) referansla karşılaştırılır. Sayım uygulama düzeyindedir;
  yoğun kalite koşusu bir SSD hız veya üretim gecikmesi ölçümü değildir.
  KV yalnız GPU'da kalır; dosyaya yazılmaz.

## RTX 4090 ölçümü: geçmişin hangi kısmı kaybı taşıyor?

İki sekiz-token geçmişi canlı GPU tensorlarından kuruldu. Her saf kontrolün
122.880.000 suffix logiti tek geçişli arşiv karşılığına tolerans içinde uydu.
W4 kontrolde en büyük mutlak fark 0,00024224, deneysel geçmişte 0,00118447;
iki kontrolde de 3.840/3.840 argmax aynı. Yedi koşulun GPU cross-entropy
değerleri kaydedilmiş logitlerden bağımsız CPU FP64 hesabıyla doğrulandı.

| Suffix için kullanılan sekiz-token geçmişi | PPL ↓ | W4'e göre ortalama ΔNLL (nat/hedef) |
|---|---:|---:|
| A: W4 K ve V | 58,3104 | 0 |
| B'den yalnız K | 65,6945 | +0,11923 |
| B'den yalnız V | 530,8073 | +2,20862 |
| B'den hem K hem V | 718,7590 | +2,51175 |
| B'den K ve V yalnız katman 0–1'de | 58,3832 | +0,00125 |
| B'den K ve V yalnız katman 2–31'de | 718,3880 | +2,51123 |

K ve V ana etkilerinin toplamına ek etkileşim **+0,18389 nat**. İlk iki
katmanda doğrudan değiştirilenler prompt projeksiyonlarıdır; sonraki otuz
katmanın ağırlıkları hiç değişmedi. Ancak bu katmanların prompt aktivasyonları
ve onlardan üretilmiş K/V geçmişi değişti. Sonraki katmanların bu **birleşik**
geçmişi ortalama farkı neredeyse bütünüyle taşıyor. Bu, tek bir katmanın,
başın veya tokenın sorumlu olduğunu ya da geç katmanların V projeksiyonunu
tek başına daha yüksek hassasiyete almanın onarım sağlayacağını göstermez.

**Aynı residual'ları sekiz adım geciktirmek:** PPL 58,0802. W4'e göre fark
yalnız −0,00396 nat (22/32 pencerede daha iyi). Erken W6'ya göre ortalama
−2,51570 nat, ama yalnız **14/32** pencerede daha iyi. Erken W6 eksi W4
pencere farkının medyanı −0,0093, üst çeyreği +6,8244 nat. Büyük ortalama
zararı az sayıda ağır bozulma sürüklüyor; bütün promptlarda sistematik bir
iyileşme veya genel kalite kazanımı iddiası yok. Eğitim tarafındaki bu
tanı, yayın için bağımsız held-out kıyası, hata bandı veya kalite–gecikme
Pareto sonucu değildir. Hiçbir kontrol varsayılan çalıştırma yolunu değiştirmez.

## JIT zamanlama ve gerçek trafik

Her politika için ayrı soğuk 256 MiB GPU + 256 MiB RAM seçici-base oturumu.
Başka bir model kopyası native yola yüklenmedi. Önbellekte olmayan paketler
doğrudan okuma ve kayıtlı RAM kademesinden geçti. Her iki zamanlamanın
**16 adım toplamı**, ayrı native sayaçlarından:

| Ölçü | Erken W6 | Gecikmiş W6 |
|---|---:|---:|
| Paket isteği / işlenen chunk | 378.112 | 378.112 |
| Hizalı SSD okuması (B) | 53.367.275.520 | 53.367.275.520 |
| Mantıksal SSD okuması (B) | 52.022.608.896 | 52.022.608.896 |
| Ağırlık H2D (B) | 55.498.945.536 | 55.498.945.536 |
| GPU / RAM isabeti | 15.360 / 15.360 | 15.360 / 15.360 |
| Maks. mutlak logit farkı | 0,00022388 | 0,00004006 |

Her iki yolda 16/16 argmax eşleşti (toplam 1.024.000 logit tolerans içinde).
GPU KV 32 katmanda 1'den 16 konuma büyüdü; her adımda 224 projeksiyon yürüdü.
RAM isabetleri hâlâ H2D gerektirdiği için H2D, SSD baytlarından büyük olabilir.
Sayaçlar kurulumdaki bütünlük taramasını, fiziksel NAND baytlarını veya
depolama denetleyicisi trafiğini ölçmez. Bu eşitlik **istek toplamı** için;
iki zamanlamanın adım başına maliyetleri farklıdır. Süre kıyası yapılmadı.

## Yeniden çalıştırma

Test edilen kaynak `3913a3b`. Ubuntu 24.04, Linux 6.11.0-28, Samsung 980 PRO
NVMe/ext4, RTX 4090, NVIDIA 580.178.04, sm_89, nvcc 12.0, GCC 12.4, Torch
2.7.1+cu126; offline eager attention ve FP32, TF32 kapalı. Yoğun tanı
projeksiyon başına tek GPU ağırlık tamponu kullanır. Aktif KV bağımsız
koşullar arasında karışmaz; hibritler aynı girdinin ayrı GPU geçmişlerinden
oluşturulur. Native koşuda batch=1, ilk fit penceresi, 16 teacher-forced adım,
iki yeni oturum; warm-up yok. Model ve Python ortamı:
[önceki paketleme ve doğrulama](MISTRAL_STREAMING_PILOT.md).

Mac ve Ubuntu'da 280 Python testi, smoke ve iki golden dosyası geçti.
Mac'te CUDA açıkça kapalı: 10 native test geçti, 16 platform testi atlandı.
Ubuntu'da kullanılan CUDA derlemesinin 26 native testi de geçti. Deney
betikleri denetlenmiş temiz kaynakla eşleştirildi; iki bağımsız CPU skor
denetiminin JSON çıktıları bayt düzeyinde aynı. Ham logitler yalnız Ubuntu
deney dizinindedir; [handoff](HANDOFF.md) küçük özetlerin SHA-256'larını verir.

```sh
# Test edilen Ubuntu kaynak kopyasının kökünde:
export PYTHONPATH=src HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
PREV=/home/ilkergalipatak/harpq-signal.UUfSZJ
MODEL=/home/ilkergalipatak/harpq-mistral.1EkKjY
LIB=/home/ilkergalipatak/harpq-mixed.IZ5ueW/src/build/cuda/native/cuda/libharpq_torch_projection.so
OUT=$(mktemp -d)
"$PY" scripts/run_mistral_kv.py --previous "$PREV" --pilot "$MODEL" --library "$LIB" --output "$OUT/history"
"$PY" scripts/audit_mistral_kv.py --previous "$PREV" --root "$OUT/history" --output "$OUT/scores.json"
"$PY" scripts/check_mistral_kv_stream.py --previous "$PREV" --pilot "$MODEL" --library "$LIB" --output "$OUT/native"
"$PY" scripts/audit_mistral_kv_stream.py --previous "$PREV" --root "$OUT/history" --native "$OUT/native" --pilot "$MODEL" --output "$OUT/packets.json"
```
