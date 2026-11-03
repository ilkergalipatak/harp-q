# HARP-Q — B1 sonrası 2/4-bit temsil tanısı

Tarih: 2026-11-03. Kaynak: `0b8dc2ca3562e50d7667fd5c177db46a4a985593`.
Bu belge mevcut **eğitim tanı kayıtlarının yeniden analizidir**. Yeni model, GPU koşusu,
kuantizer veya held-out kalite sonucu değildir. B1'in başarısız kabul kararı değişmedi.

## Bulgular

Üç B1 kalibrasyon örnekleminin her birindeki 154 matris incelendi. Aşağıdaki aralıklar,
matrisler üzerinde eşit ağırlıklı medyanın üç örneklem arasındaki minimum/maksimumudur.
Yerel çıktı hataları, her projeksiyonda eğitim verisinden alınmış 256 FP16-teacher giriş
satırı üzerindedir; 65.536 token'ın tamamı üzerinde ölçülmüş çıktı hatası değildir.
Fitter'ın giriş ikinci momentleri ise 65.536 token'ın tamamından hesaplanmıştır.

| p2 / nominal 4-bit tanısı | Attention, 88 matris | MLP, 66 matris |
|---|---:|---:|
| Pozitif / negatif ağırlık MSE medyanı | 2,4695–2,4700 | 2,4202–2,4213 |
| Ortalama `(Q-W)` hatası negatif matris | Her örneklemde 88/88 | Her örneklemde 66/66 |
| Yerel çıktı hatası / simetrik RTN4 hatası medyanı | 1,0664–1,0686 | 1,3131–1,3165 |
| Yerel çıktı hatasında RTN4'ten iyi matris | 27–29/88 | 2/66 |
| Tam çıktı hata enerjisi / diagonal tahmin medyanı | 1,0317–1,0353 | 1,0148–1,0151 |

p1 / nominal 2-bit yerel göreli çıktı MSE medyanları attention'da 0,06379–0,06447,
MLP'de 0,16516–0,16855. Bu aşamada ortalama `(Q-W)` işareti **154/154 matriste pozitif**;
p2'de işaretin tersine dönmesi, aşamalar arasındaki hata paylaşımını incelemeyi gerektiriyor.
Bu ağırlık-bias bulgusu, üretilen metin veya tüm model logits bias'ı değildir.

p1'de en yüksek yerel göreli hatalar ağırlıkla orta katmanların `o_proj` matrislerinde;
p2'de erken `v_proj` matrisleri de öne çıkıyor. Bu sıralama nedensel katman ablasyonu değildir.
Bir sonraki pilot yalnız bu en kötü matrisleri seçmeyecek; önceden belirlenmiş mimari örneklem
kullanacak. Yerel teacher girdilerindeki hata, model boyunca biriken hidden-state hatasını ölçmez.

## Koddan doğrulanabilen mekanizmalar

`src/harpq/quantization.py` mevcut seviyeleri `{-2,-1,0,1}`, ölçekleri sonlu ve negatif
olmayan FP16 olarak tanımlar. Dolayısıyla bir grubun ilk k aşamasının temsil aralığı:

```text
Q_k = sum(s_j * c_j),  s_j >= 0,  c_j in {-2,-1,0,1}
S_k = sum(s_j)
Q_k in [-2*S_k, +S_k]
```

İki aşama 16 kod çifti sağlar; bunların hepsinin farklı bir toplam verdiği garanti değildir.
Nominal 4-bit kod kapasitesi, serbest affine 16-seviyeli bir W4 grid ile aynı temsil ailesi
anlamına gelmez. Asimetrik aralık ile gözlenen pozitif/negatif hata farkı tutarlıdır, fakat
bu tek başına model PPL kaybının nedenini kanıtlamaz.

`src/harpq/calibration.py` ilk iki aşamayı şu hedefle uydurur:

```text
L = 0.05 * E_diagonal(prefix1) + E_diagonal(prefix2)
```

Kabul koşulu toplam hedefin azalmasını ve p2 diagonal hatasının kötüleşmemesini korur.
p1 hatasının ayrı olarak iyileşmesini veya faydalı dil-modeli kalitesini korumaz. Sayısal
ölçeklerin iki başlangıç / sekiz tur ile aranması da küresel optimum garantisi değildir.
Bu bir test/decoder hatası tespiti değil, mevcut tasarımın açık sınırıdır.

Diagonal ağırlık `m2/mean(m2)+0.01` kullanır; girişler arası çapraz terimleri dışarıda bırakır.
Tanıdaki tam/diagonal hata oranının medyanı p2 için 1'e yakındır. Bu, bu örneklerde sabit
ağırlık hatasının çapraz terimlerinin medyan etkisinin sınırlı olduğunu gösterir; Hessian
tabanlı farklı bir hata yönü seçmenin veya sequential compensation'ın faydasız olduğunu
**göstermez**. Her iki hata hesabı aynı 256 tanı girdisini kullanır; bunlar fitter'ın tüm
kalibrasyon verisi üzerindeki optimize ettiği hedefle birebir aynı ölçüm değildir.

## Bir sonraki deney için çıkarım

Önce kod seviyeleri ile p1/p2 hedef ağırlığını kontrollü bir 2×2 tanı deneyinde ayırmak
öneriliyor. Mevcut seviyeler ve dengeli `{-1.5,-0.5,0.5,1.5}` seviyeler, düşük/eşit base
ağırlığıyla karşılaştırılabilir. Dengeli seviyeler burada **sayısal karşı-örnek**, yeni bir
HARP-Q dağıtım biçimi değildir. Mevcut v2 decoder farklı değerler çözeceği için bu diziler
v2 pack olarak yazılamaz. Ayrıca dengeli grid sıfır içermez; residual hata monotonluğu
eski koddaki sıfır-seviyesi gerekçesiyle ileri sürülemez.

Amaç hemen bir yöntem seçmek değil, daha pahalı full-Hessian/native-format çalışmasının hangi
hipoteze dayanacağını belirlemektir. Lokal kazanım global PPL kazanımı sayılamaz. Başarısız
dört koşul da saklanmalı; olumlu tanıdan sonra ayrı bir onaylı tam-model protokolü gerekir.
Eski validation/test verisini yeniden ayar yapmak için kullanmak veya "yeni test" diye
adlandırmak doğru değildir.

İkinci dereceden PTQ, aktivasyon bilgisi ve dönüşüm tabanlı düşük-bit yöntemler zaten araştırılmış
alanlardır: [GPTQ](https://arxiv.org/abs/2210.17323) yaklaşık ikinci dereceden bilgi kullanır;
[QuIP](https://arxiv.org/abs/2307.13304) kuadratik hedef ile ortogonal ön/son işlemleri birlikte
ele alır; [AWQ](https://arxiv.org/abs/2306.00978) aktivasyon bilgisinden yararlanan kanal
ölçeklemesi önerir. Bu kaynaklar alternatif araştırma yönlerini destekler; buradaki hata
nedeninin veya HARP-Q yeniliğinin kanıtı değildir. Yeni yöntem üstünlüğü iddia edilmiyor.

## Kanıt ve yeniden hesaplama

Yerel kayıtlar: `build/w4-final-evidence.btIha1/harpq-2026110{3,4,5}/inventory.json`.
Bütün inventory hashleri dondurulmuş artifact set ile doğrulandı. Artifact set SHA-256:
`ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034`.
Orijinal sonuç/kanıt dosyaları değiştirilmedi. Aşağıdaki komut mevcut dosyalarda çalışır:

```sh
PYTHONPATH=src /Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 - <<'PY'
import hashlib, json
from pathlib import Path
import numpy as np
root = Path('build/w4-final-evidence.btIha1')
path = root / 'artifact-set.json'
assert hashlib.sha256(path.read_bytes()).hexdigest() == 'ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034'
catalog = json.loads(path.read_text())
for seed in (20261103, 20261104, 20261105):
    path = root / f'harpq-{seed}' / 'inventory.json'
    expected = catalog['artifacts'][f'harpq-{seed}']['snapshot']['files']['inventory.json']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    rows = json.loads(path.read_text())['matrices']
    assert len(rows) == 154
    for category in ('self_attn', 'mlp'):
        group = [r for r in rows if category in r['name']]
        errors = [r['prefix_errors'][1] for r in group]
        print(seed, category, 'positive/negative MSE', np.median([
            e['positive_weight_mse']/e['negative_weight_mse'] for e in errors]),
            'negative bias', sum(e['signed_weight_bias'] < 0 for e in errors),
            'full/diagonal', np.median([
            e['output_error_energy']/e['diagonal_error_energy'] for e in errors]))
PY
```

Bu inceleme yeni CPU/GPU performans testi değildir. Mevcut 201 testin başarılı kayıtları
korunmuştur; incelemede quantizer, native kod, bağımlılıklar veya kongre metni değiştirilmedi.
