# Mistral blok 2: okumadan önce W6 düzeltmesini tahmin etmek

**Ön kayıt.** [Sıra deneyinin](MISTRAL_CHANNEL_GROUPS.md) iki satırlık
geometrisi, sınanacak tek geometri. W4 taban değişmez. Adayın tek hiperparametresi
32 boyut; sonuç görüldükten sonra değiştirilmez. Farklı ve sabit 32 WikiText
train, 64 WikiText test ve 64 Shakespeare penceresi, her birinde 64 konum.
Testte önceki metinlerle koordinat/12-token çakışmaları dışarıda.

Kalibrasyon girdilerinin merkezlenmemiş ilk 32 temel bileşeni V. Her kanal
için (up6−up4) ağırlık farkının bu bileşenlerdeki izdüşümünü sakla. Girdi
üzerindeki tahmin: W4 gate² × (tahmini up düzeltmesi² + öngörülemeyen
varyans). Son terim, girdi normunun açıklanmayan kısmına göre ölçeklenir.
Yalnız V, katsayılar (FP16), kanal başına varyans ve ortalama artık girdi
enerjisi (FP32) gerekir. Adayın kararı gerçek up6 ve down'dan önce sabitlenir.
Karşılaştırmalar aynı metinde: sabit en iyi eğitim paketleri, gate²,
gate² × eğitimdeki koşulsuz ortalama düzeltme enerjisi, hata bilen oracle.
Down W6 ve özgün eksen ortak. Kontrol tabloları adayın girdisi değildir.

Bir konumda 3.784.704 B residual çerçeve bütçesi. İki satırlı 4 KiB
çerçevelerden sıcakta 924; ilk konumda tahmin dosyası da aynı bütçeden
alındığında 621. Kontrollerde tam 924: ilk konumdaki rakip lehine muhafazakâr
karşılaştırma. İki panelde ayrı: gizli hatanın ≥%50'si geri alınmalı,
statik üzerinde ≥10, yalnız gate üzerinde ≥3 yüzde puan kazanılmalı; down
sonrası ≥%30 ve statikten iyi olmalı. Fiziksel talep okuma adayı olmak için
ayrıca yalnız koşulsuz varyans kontrolünü de iki panelde gizli ve down hata
kazanımında geçmeli. İlk konum ve sıcak sonuçlar ayrı, dil kalitesi değil.

**Sonuç: ilerletme.** GPU 0, RTX 4090, WSL2/ext4, sürücü 610.88, Torch
2.7.1+cu126, TF32 kapalı, 4 GiB host cgroup/swap yok. Sekiz ayrı süreç;
her panelin gerçek ilk 18 W4 projeksiyonu yeniden yürütüldü. Seçici yalnız
doğrulanmış aktivasyonları, W4 gate ve araştırma tablolarını gördü; metni,
checkpoint'i ve up residual dosyalarını göremedi. Dil modeli hız testi değil.

| Geri alınan gizli hata | WikiText-test | Shakespeare |
|---|---:|---:|
| Sabit / yalnız gate | %25,05 / %45,72 | %23,89 / %46,34 |
| Gate × koşulsuz varyans | %46,12 | %46,58 |
| 32 bileşenli seçici, sıcak / ilk konum | %47,87 / %39,43 | %46,78 / %38,56 |
| 924 pakette oracle | %64,85 | %65,24 |
| Down sonrası, sıcak seçici | %47,49 | %46,45 |

Kaynak ve cihazda 1.236.996 B katsayı, iki küçük matris çarpımı
589.824 MAC/konum (sıralama hariç). Tek girdi, ortak gate hazır:
CUDA event ile yalnız gate 92–94 µs, tahminli seçim 199–208 µs
(4 dengeli sıra, sıra başına 4 ısınma ve 20 çağrı); uçtan uca süre değil.
Hata kazanımı aynı büyüklükte iki metne taşınmadı: koşulsuz kontrole göre
gizli hata farkının eşlenmiş pencere-bootstrap %95 aralığı WikiText'te
+1,53…+2,00 yp; Shakespeare'de +0,18…+0,21 yp. Sabit seçime kıyasla
iyileşme tek başına terfi için yeterli değil. 924 sayfa/konum sıralanınca
ortalama 739–740 ayrı bitişik aralık; gerçek SSD okuması yapılmadı.

WSL çalışma kökü `qpredict.Nw7uUv`. Yeni çıktı dizininde
`scripts/freeze_qgroup.py --after-qgroup ...`, sonra
`scripts/launch_qpredict.py PARENT STUDY MODEL PACKS CRC LAYOUT`.
CPU üzerinde saklanan pencere enerjilerini yeniden hesaplama:

```sh
PYTHONPATH=src:scripts python scripts/audit_qpredict.py build/qpredict-Nw7uUv \
  3d4ad6efb740c85d7535c0578cba156973d0f8762c2dd54acfcb799ec130291e \
  c7f91e21aecb0b60eb53635a265d0fa72c1d8bc8fc5b03f0f4359fa4c29a62a4 \
  15535fa91e80896cd7aac38148f8516f78930bfb67067aace861cdf8d609535e
```

Mac ve WSL raporu SHA-256 `da3e51b8e258e32866cc5fcc632299d1061a1baec793363d200c0793e01f601a`.
WSL'de `--verify-plans` gerçek seçim dosyalarını da doğrular; sonuç
`17b7c7c56189e71e3ed4e964e24c9211bdc68456b75f5b602063cef2c57f55d1`.
