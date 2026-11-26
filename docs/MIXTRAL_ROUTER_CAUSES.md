# Mixtral blok 0: düşük bitte router neden başka uzman seçiyor?

26 Kasım 2026 · RTX 4090 · Mixtral-8x7B-v0.1 · yalnız mevcut shard 1/19.
[Önceki 16 bağlamlı panelin](MIXTRAL_BLOCK0_PANEL.md) aynı 64 konumu; yeni veri veya shard indirilmedi.
Ana karşılaştırma: özgün **BF16 ağırlıklar ve BF16 aktivasyonlarla** hesaplanan ilk iki uzman ile HARP-Q'nun gerçek seçimi. Her ikisinde üç konum prefill, bir konum KV ile decode. ID'ler sıfır tabanlıdır.

| Hassasiyet | Aynı sıra | Yalnız sıra ters | Bir uzman değişti | İki uzman değişti | Farklı küme okunan prefill / 16 | Farklı küme okunan decode / 16 |
|---|---:|---:|---:|---:|---:|---:|
| W2 | 18 | 7 | 31 | 8 | 11 | 10 |
| W4 | 39 | 4 | 21 | 0 | 8 | 5 |
| W6 | 51 | 0 | 13 | 0 | 6 | 1 |
| W8 | 57 | 0 | 7 | 0 | 4 | 1 |

İlk dört sütun **konum** sayar (satır toplamı 64). Son iki sütun **ileri geçişi** sayar:
gerçek JIT izinde okunan uzman kimlikleri ile BF16 rotası aynı paket düzeninde kullanılsaydı
gerekecek kimliklerin birleşimi karşılaştırılır. BF16 için SSD trafiği ölçülmüş değildir.
Bir birleşim yalnız bir uzmanın düşmesiyle de değişebilir. BF16 birleşiminde olmayan bir uzmanın
paketlerinin gerçekten okunduğu prefill sayıları W2/W4/W6/W8 için **6/5/5/2**;
decode için **10/5/1/1**. Uzman kimliği değişmesi daha fazla bayt okunduğu anlamına gelmez.

## Hangi konumlar?

Her hücrede soldan sağa konum **0, 1, 2, 3** gelir. `=` aynı sıra, `~` yalnız ters sıra,
`1` bir farklı uzman, `2` iki farklı uzman. Son karakter tek token'lı decode'dur.

| Bağlam | W2 | W4 | W6 | W8 |
|---|---|---|---|---|
| c00 | `==11` | `==11` | `===1` | `===1` |
| c01 | `1111` | `1=1=` | `1===` | `====` |
| c02 | `1111` | `11==` | `11==` | `====` |
| c03 | `=11=` | `====` | `====` | `====` |
| c04 | `1~22` | `1=11` | `==1=` | `==1=` |
| c05 | `1==1` | `===~` | `====` | `====` |
| c06 | `=112` | `=1~1` | `====` | `====` |
| c07 | `2==1` | `===1` | `====` | `====` |
| c08 | `111~` | `1===` | `11==` | `=1==` |
| c09 | `1~~=` | `1===` | `1=1=` | `1===` |
| c10 | `21~=` | `~===` | `====` | `====` |
| c11 | `1===` | `====` | `====` | `====` |
| c12 | `111=` | `1===` | `11==` | `11==` |
| c13 | `1==2` | `11=1` | `1===` | `====` |
| c14 | `1~22` | `1=1=` | `1===` | `1===` |
| c15 | `=1~1` | `1==~` | `====` | `====` |

[Tüm 256 karar: token, BF16/JIT sıralı çiftleri, giren/çıkan uzman ve skor farkları](MIXTRAL_ROUTER_POSITIONS.tsv) ·
[Tüm 128 ileri geçiş: beklenen BF16 birleşimi, gerçekten okunan uzmanlar ve uzman paket baytları](MIXTRAL_ROUTER_WINDOWS.tsv).

- **W4, c05:3:** BF16 `7,2`, JIT `2,7`. Aynı iki uzmanın paketleri okundu. Sıra ters; karışım ağırlıklarının aynı olduğu iddia edilmiyor.
- **W4, c00:3:** BF16 `1,5`, JIT `1,3`. Decode sırasında uzman 3'ün paketleri okundu, 5'inkiler okunmadı. Bir önceki örnekle aynı **191.365.120** uzman baytı, farklı kimlikler.
- **W4, c00:2:** `3,2 → 3,5`; fakat ilk iki konum zaten uzman 5'i gerektiriyordu. Üç konumun prefill birleşimi `2,3,5,6 → 3,5,6`: *yeni* uzman paketi gerekmedi, 2 düştü.
- **W2, c04:3:** `1,4 → 0,7`. Bu decode için iki uzman da değişti.

## Neden değişiyor?

Gate kuantize edilmedi; embedding, iki norm ve gate ağırlıklarının shard ile aynı olduğu doğrulandı.
Yeni müdahalede uzman FFN'lerini çalıştırmadan attention, residual bağlantı ve ikinci normdan sonra
gate'e ulaştık. Sabit gate ile **yalnız Q/K/V/O ağırlıklarının** özgün veya paketlenmiş sürümü seçildi.
Her prefix için 16 kombinasyon (ortak tümü-özgün kontrolü dahil), aynı bağlam ve aynı FP32 aritmetik.
Bu düzen gerçek BF16 referansından ayrı olarak, yuvarlama biçimini değiştirmeden ağırlık
kuantizasyonunun etkisini sınar. JIT'in paket okuma kayıtları bu yoğun tanı koşusundan değil,
önceki bağımsız tam-blok koşusundandır.

| Ölçüm | W2 | W4 | W6 | W8 |
|---|---:|---:|---:|---:|
| Gate girdisinde medyan göreli L2 değişimi | %68,5 | %35,7 | %23,2 | %12,4 |
| BF16 ikinci–üçüncü skor farkı: uzman kümesi değişenlerde medyan | 0,2305 | 0,1230 | 0,0313 | 0,0273 |
| Aynı fark: uzman kümesi korunanlarda medyan | 0,6191 | 0,5723 | 0,5332 | 0,4961 |
| Yalnız Q / K / V / O özgün değere döndürülünce geri kazanılan küme sayısı¹ | 4 / 5 / 14 / 4 | 3 / 4 / 7 / 7 | 0 / 0 / 7 / 2 | 0 / 1 / 3 / 2 |
| V **ve** O birlikte özgün: kalan küme uyuşmazlığı / 64 | 16 | 5 | 1 | 0 |

¹ Başlangıçta değişen kümeler arasındaki kurtarma sayıları; aynı konum birden fazla sütunda kurtulabilir. Toplanamaz.
W4'te V+O birlikte özgüne çevrilince 21 uyuşmazlığın 17'si düzelirken daha önce doğru olan bir konum bozuldu: **5/64** kaldı.
Bu BF16 kaynak değerlerini FP32'de kullanan bir tanı müdahalesi; W6/W8 residual paketiyle aynı şey değildir.

Gate girdisindeki değişimi sabit gate ağırlığıyla çarpmak, sekiz uzmanın skorlarındaki
değişimi tüm konumlarda **1,03 × 10⁻⁶** azami mutlak hatayla açıkladı (FP32 kontrolü).
Tümü kuantize attention'ın skorları yoğun tam-blok referansına birebir eşit, JIT'e en fazla
**1,79 × 10⁻⁶** uzaklıktaydı; sıralı çiftler dört prefix'te de 64/64 aynıydı.
Dolayısıyla bu panelde sapmayı açıklamak için yanlış paket okunması veya uzman FFN hatası gerekmiyor:
router'a **gelen aktivasyon** değişiyor. İkinci ve üçüncü uzmanın puanları yakın olduğunda
üyeliği değiştirecek fark daha küçük. Küçük marj tek başına değişimi garanti etmez;
skor değişiminin yönü de önemlidir.

**Referans duyarlılığı:** Kaynak BF16/3+1 ile BF16 kaynak ağırlıklarını FP32/4 işleyen eski
kontrolün sıralı çiftleri 64/64 aynı. BF16/4 ile BF16/3+1 ise 63/64 aynı:
`c06:3` konumunda `1,7` yerine `1,0` (3+1); 3+1'de ikinci–üçüncü skor farkı sıfır.
`c04:0`'da ilk iki BF16 skor eşit. Eşitliklerde yeniden sıralama yapılmadı; GPU'nun
gerçekten seçtiği sıralı çift saklandı. “Özgün” seçim, aritmetik ve yürütme düzenine bağlıdır.

## Tekrarlama ve sınırlar

Ubuntu 24.04.4, RTX 4090, sürücü 580.178.04, Torch 2.7.1+cu126, Transformers 4.51.3,
batch=1, deterministik eager attention; TF32 kapalı, router softmax FP32. BF16 kolda projeksiyon
ve gate çıktıları BF16, HF'nin kendi norm/softmax iç yükseltmeleri korunur. Her bağlamda KV sıfırlanır.
Konum ve I/O tabloları küçük türetilmiş verilerdir; ağırlıklar ve ham izler Git dışında.
İki bağımsız GPU koşusunun sıkıştırılmış skor/rota kaydı bayt düzeyinde aynı;
yeniden denetimde iki TSV ve özet JSON da birebir aynı. 573 Python testi Mac ve Ubuntu'da geçti.

```bash
cd /home/ilkergalipatak/harpq-mixtral-router.iZ0QLq/audit-src  # 507d71d
R=/home/ilkergalipatak/harpq-mixtral-router.iZ0QLq
PANEL=/home/ilkergalipatak/harpq-mixtral-panel.eBSA4p
OLD=/home/ilkergalipatak/harpq-mixtral-first.aV9Pq2
IDS=/home/ilkergalipatak/harpq-mistral-quality.15MQVA/protocol/ids.npy
LIB=/home/ilkergalipatak/harpq-expert-packet-auth.a5Vzzl/bridge/build/trace/native/cuda/libharpq_torch_projection.so
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
NEW=$(mktemp -d /home/ilkergalipatak/harpq-router-repeat.XXXXXX)
"$PY" scripts/capture_mixtral_router.py --panel "$PANEL" --ids "$IDS" --library "$LIB" \
  --package "$OLD/demand-check/package" --shard "$OLD/model-00001-of-00019.safetensors" --out "$NEW/evidence"
"$PY" scripts/audit_mixtral_router.py --panel "$PANEL" --ids "$IDS" --capture "$NEW/evidence" --out "$NEW/result"
cmp "$R/result/audit.json" "$NEW/result/audit.json"
```

GPU kaydı SHA-256: `1b86f44bed6f3bc3e098f313feb2957441ad05f9f829cd205915a7292d0c9998`.
Denetim JSON SHA-256: `c52e15ecdc5a5fbd40d8ee42131079cdf7810cf612e00ac9defc3218ff371953`.
Önceki paket izi, konum ve pencere TSV hash'leri denetim JSON'unda mevcuttur.

Bu yalnız ilk blokta, 16 kısa bağlamla yapılmış bir mekanizma deneyidir; hız, perplexity veya
üretim kalitesi sonucu değildir. Sonraki sınanabilir hipotez: Q/K ile uzmanları W4'te tutup
yalnız V/O'ya W6 veya W8 residual paketleri vermek. Politika seçimini bu panelle dondurup
aynı shard'dan **ayrı bağlamlarda** uzman kümesi uyumu, ek paket baytı ve gecikmeyi birlikte ölçmek gerekir.
