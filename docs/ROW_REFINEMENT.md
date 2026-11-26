# Son 2-bit paketi hangi çıktı satırlarına gelmeli?

**Önceden sabitlenen soru:** Mevcut Mistral-7B'de her FFN çıkışının
(`down_proj`, 4.096×14.336) ilk üç aşaması tam ise, dördüncü aşamayı eşit
fiyatlı 32 çıktı grubunun yalnız 16'sına getirelim. Bu bir W6/W8 karışımıdır;
hiçbir temel paket atlanmaz. Mixtral `w2` aynı şekildedir; deney eğitilmiş
Mixtral yönlendirmesi veya HARP-Q native SSD performansı değildir.

32 katmanın hepsi ve önceden mühürlü WikiText kaynakları: 32 eğitim ve 64
ayrı değerlendirme penceresi, her biri 64 girdi. İlk 8 konum W4, sonra
gate W4/up W6/down W8 referansı; yalnız son 56 konumda karar verilir.
Referans aktivasyonları her kolda aynıdır. Amaç W8 down çıktısına uzaklıktır,
özgün BF16'ye uzaklık veya perplexity değildir. Önceki dil deneylerinde
kullanılan bu pencereler yeni bir kör yayın testi değildir.

- Her token ve 128 çıktı satırı için gerçek düzeltme enerjisi
  `||y8-y6||²`. Tüm 32 grubun toplamına böl; seçilmeyenlerin payı kayıptır.
- Güçlü sabit kontrol: eğitimde ortalama gerçek enerji payı en yüksek 16
  grup. Aynı eğitim hedefine göre hiçbir başka sabit 16 grup daha iyi değildir.
- Aday: yalnız mevcut girişin kanal enerjisi `x[j]²` ve çevrimdışı tablo
  `sum_i (W8[i,j]-W6[i,j])²` ile puanla; i, o 128 satırdır. Tabloyu
  katman maksimumuna bölüp FP16 sakla. Eğitimde gerçek payın ortalaması
  ile öngörülen payın ortalaması arasındaki oranla her grubu ölçekle (FP32).
  Değerlendirme çıktıları seçiciye verilmez. Eşit puanda küçük satır grubu.
- Tanısal tavan: gerçek token düzeltmesini önceden görerek seçilen 16 grup;
  çalıştırılabilir bir yöntem değildir. Her karar için paket sayısı, mantıksal
  ve 4 KiB hizalı baytlar gerçek mühürlü indeksten eşit çıkmalıdır. Ön hesap
  ve ek tablo belleğini bedava sayma; çok tokenlı grubun okuma gereği
  seçilen satırların **birleşimidir**.

**Karar:** Her token ve katmana eşit ağırlık. Adayın sabit kontrole göre
eksik enerji payındaki ortalama mutlak düşüşü ≥0,01, 32 katmanın en az
24'ünde iyileşme ve 64 pencereyi ikişer komşu pencere olarak öbekleyen
10.000 tekrarlı eşlenik bootstrap'ın alt %95 sınırı >0 olursa **ayrı
uçtan uca kalite deneyine** geç. Sağlanmazsa bu kural için native
seçmeli okuma geliştirme. Fiziksel tasarruf veya hız iddiası için ayrıca
gerçek native okuma, kopya ve gecikme kanıtı gerekir.

## Tekrar koşma ve bağımsız denetim

Protokol ve saf karar testi `cd7a403`, Ubuntu ölçüm kodu `9ab410d`,
bağımsız denetleyici `6d6c993`. Donanım: Ubuntu 24.04.4, tek RTX 4090,
24.564 MiB, sürücü 580.178.04. Mevcut mühürlü Mistral-7B paketi ve
önceden kaydedilen korpus kullanılır; ağdan ağırlık alınmaz. Çalışma dizini
`/home/ilkergalipatak/harpq-row-refine.ZJrT6T`. Bu bir eşlenik sayısal
deney: 96 pencere tek batçta, 64 konum, KV yeniden kullanılmaz, TF32
kapalı, FP32 hesap; ısınma, gecikme ve fiziksel disk ölçümü yoktur.

```sh
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts
"$PY" scripts/score_row_refine.py "$CAL_NPY" "$HOLDOUT_STUDY" \
  "$PACKET_KERNEL_ROOT/study" "$NEW_SCORES"
"$PY" scripts/audit_row_refine.py "$NEW_SCORES" "$NEW_AUDIT_JSON"
```

`NEW_SCORES` ve `NEW_AUDIT_JSON` yeni hedefler olmalı. GPU çalışırken
ilk üç aşamanın ağırlığı ile dört aşamanın ağırlığı aynı sıkıştırılmış
paketten açılır. Ölçüm alınırken sonraki katmana kesintisiz W8 çıkışı
gider; yani bu deney seçimin 32 katmanda birikmiş dil hatasını içermez.
Denetleyici kaydedilmiş tüm seçimleri bağımsız sıralama ile yeniden kurar;
ayrıca her katmanda dört giriş/çıkış tanığından düzeltme enerjisini ve
tahmin puanını CPU'da FP64 ile tekrar hesaplar.

## RTX 4090 sonucu: bu seçici için dur

32 eğitim penceresiyle sabitlenen iki kural, ayrı 64 penceredeki aynı
3.584 sıcak konuma ve 32 katmana uygulandı (114.688 katman–token kararı).
Karşılaştırma **yalnız eksik dördüncü aşama düzeltmesinin enerji payıdır**;
aşağıdaki değerler dil modelinin hata oranı değildir. Düşük daha iyi.

| Hangi 16 satır grubu? | Uygulama sırasında gereken bilgi | Eksik pay |
|---|---|---:|
| Eğitimde en iyi sabit 16 | Katman başına sabit liste | %49,2881 |
| Giriş kanal enerjisiyle seçilen 16 | O andaki giriş + önceden hesaplanan tablo | %48,8508 |
| Gerçek düzeltmeyi bilen 16 | W8 ve W6 çıktılarının ikisi; yalnız tanısal tavan | %44,9237 |

Adayın sabit kontrole üstünlüğü **0,4373 yüzde puanı** (%95 eşlenik
aralık 0,4250–0,4494), 32/32 katmanda olumlu. 1,00 puanlık ön eşiği
geçmedi. Kararlar %99,01 oranında sabit listenin dışına çıktı; daha çok
değişim, aynı ölçüde daha doğru karar anlamına gelmedi. Kusursuz seçimle
ölçülebilir alan 4,3644 puan; mevcut aday bunun yaklaşık onda birini
yakaladı. Bu deney satır seçiminin tüm biçimlerini çürütmez.

Bir katmanın yalnız dördüncü aşamasında, tek konum için iki kuralın da
maliyeti 32 paket / 7.864.320 hizalı bayt (tam aşama: 64 / 15.728.640).
Dört ardışık konum ortak okunursa 28.672 katman–dörtlü üzerinde ortalama
**24,78/32** farklı grup gerekiyor (aralık 16–32); sabit kontrol hep 16.
Bu, dördüncü aşamanın tek token için %50, dörtlü için ortalama %77,42
kapsanması demek. Bunlar indeksteki istek kapsamı; önbellek isabeti, fiziksel
SSD trafiği, bant genişliği veya hız ölçümü değil. Adayın FP16 tabloları ve
FP32 katsayıları ayrıca toplam 29.364.224 bayt (28,004 MiB) ister.

PyTorch 2.7.1+cu126 / CUDA 12.6. Referansın 4.096 konumunda tüm
32.000 logit için en büyük mutlak fark **0**. Bağımsız CPU denetiminde
128 katman/konum tanığının en büyük bağıl enerji ve puan farkı sırasıyla
1,43e-7 ve 1,90e-6. Tüm seçim haritalarının SHA-256 özeti ve pencere
başına kayıp, ikinci uygulama ile uyuştu. Mac ve Ubuntu'da 547 Python
testi geçti. Ham kanıt Ubuntu'da kaldı:

- `scores/receipt.json`: `2cc184b1bde2478a4b0c24c2d7684f044878fda37fef1d5020de3cd6703d9a2b`
- `audit.json`: `1c24f7a6783550603e94912b54a85cb0cdef8676d87f093d3d9431e9ef7511a2`

**Karar:** Bu diyagonal seçiciyi native okuyucuya ekleme; aynı panelde
eşiği gevşetme veya bu sonucu PPL iyileşmesi diye raporlama. SSD→RAM→GPU
çalışma yolu değişmedi. Eğitilmiş MoE'de gerçek router'ın seçtiği uzmanları
ölçmek ayrı bir hipotezdir; Mistral ölçümünü onun yerine kullanma.
