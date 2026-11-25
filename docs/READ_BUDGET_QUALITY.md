# Mistral-7B: okuma tavanı altında hassasiyet, kalite ve gecikme

**Sonuç:** Sabit W4'e göre adaptif W4→W6, yeni 32 pencerenin tamamında
kaybı düşürdü. Ancak aynı tavan altında sıcak adım başına %88 daha fazla
SSD okudu, iki ölçüm çiftinde yaklaşık %64 daha uzun sürdü ve geleneksel
Q4_K_M'nin kalite düzeyine ulaşmadı. Bu bir Pareto iyileşmesi değildir.

## Sonuçtan önce dondurulan protokol (2026-11-25)

- WikiText-2 raw validation, doğrulanmış yerel Mistral tokenizer, BOS/EOS eklemeden.
  292.994 tokenı 32 eşit dilime böl; her dilimin ortasındaki 65 ID'yi al.
  Sekiz eski 129-ID Mistral doğrulama penceresinin hiçbirine değmemeli; değilse
  dur. Hiçbir sonuç yeni pencere, politika veya eşik seçiminde kullanılmaz.
  Pencereler bu Mistral deneyi için yeni; corpus veya modelin eğitim verisi
  hakkında bağımsızlık iddiası yoktur.
- Her pencerede 64 sonraki-token hedefi. Yeni ağırlık cache'i ve GPU KV ile
  başlayan, 8 konum/grup kullanan bir istek düşünülür. Aynı 4 GiB/ileri geçiş
  ağırlık okuma tavanı altında A yalnız W4, B W4 veya W6 seçebilir. 4 GiB
  host, 2.560 MiB CUDA istemci, 256/1.280 MiB GPU/kompakt RAM base cache.
  İlk sekiz konum her iki kolda W4; B sonrasında W6'ya çıkabilmelidir.
  W6-only ve özgün BF16 değerleriyle FP32 hesap yalnız kalite referansıdır.
- Birincil: 32 pencerenin eşlenik ortalama NLL farkı (B−A, doğal log).
  Devam eşiği: ≤−0,05 nat/hedef, en az 24/32 pencerede sıkı iyileşme ve
  pencere üzerinden 10.000 tekrarlı bootstrap %95 aralığının üst sınırı <0
  (NumPy PCG64, seed 20261125). İlk sekiz ve kalan 56 hedef ayrı gösterilir.
  PPL = exp(tüm hedeflerin ortalama NLL'si). Pencereler tüm corpus değildir.
- Kalite: ayrı, sınırsız süreçte FP32 yoğun, tek matrislik oracle; farklı
  konumlardaki hassasiyetler aynı nedensel geçmişte korunur. İlk ve son
  pencerede ilk 19 konum gerçek SSD→RAM→GPU yolunda tekrar hesaplanır:
  8+8 prompt, üç tek-token öğretmen zorlamalı decode. Çıktı serbest üretim
  değil; iki kol da birebir aynı token geçmişini görür. Tüm 32.000 logit
  için atol=rtol=0,002 ve konum başına aynı argmax doğrulama şartıdır.
- Gecikme: birbirini izleyen dört soğuk süreç, sıra ilk pencere A/B, son
  pencere B/A. Model açılışı, prompt ve sıcak tek-konum gecikmeleri ayrılır.
  Disk ölçümü native muhasebe + Linux süreç blok baytları; stage kaynakları
  ve tam FP16 ölçek tablosu açık. Aynı tavan eşit tüketim değildir.
  İki çift/altı decode ölçümü genel servis gecikmesi veya Pareto üstünlüğü
  için yeterli değildir. Kalite eşiğinin geçilmesi varsayılanı değiştirmez.

İkincil, betimleyici kontrol (kalite değerleri incelenmeden eklendi):
yerel llama.cpp b6000 Q4_K_M ve Q6_K modellerine de aynı 32×64 girdi
ve sonraki-token hedefleri verilir. Tüm katmanlar GPU'da, her pencere
başında KV sıfırlanır. Bunlar **yalnız kalite** kontrolleridir; bu kipin
tüketim ve süresi sınırlı HARP-Q koşularıyla karşılaştırılmaz.

Ortam: Ubuntu 24.04.4 LTS, Linux 6.11.0-28-generic, RTX 4090,
580.178.04 sürücü, CUDA 12.0.140 araç seti, PyTorch 2.7.1+cu126;
Samsung 980 PRO/ext4. HARP-Q Release SM89, io_uring/O_DIRECT,
aşama kaynağı yeniden kullanımı, FP16 ölçek tablosu açık; aktif KV GPU'da.
Kalite oracle'ı 32 bağımsız pencereyi birlikte FP32 eager/TF32 kapalı
çalıştırır. Süre ölçümü batch=1, 16 giriş + üç tek-konum ilerletme,
her süreçte model sayfaları soğuk, haricî ısınma yok.

## Ölçülen sonuçlar

| Yol | NLL (nat/hedef) | 2.048 hedefte PPL ↓ |
|---|---:|---:|
| Özgün BF16 değerleri, FP32 hesap | 2,71513 | 15,11 |
| llama.cpp Q6_K | 2,71989 | 15,18 |
| llama.cpp Q4_K_M | 2,74049 | 15,49 |
| HARP-Q sürekli W6 (soğuk kotaya sığmayan kontrol) | 2,92246 | 18,59 |
| HARP-Q adaptif: ilk sekiz W4, kalan 56 W6 | 3,67491 | 39,45 |
| HARP-Q sabit W4 | 5,32082 | 204,55 |

W4'e göre eşlenik NLL farkının ortalaması **−1,646**, pencere medyanı
**−0,224**, bootstrap %95 aralığı **[−2,486; −0,881]**. Kazanılan pencere
32/32: dondurulan kapı geçti. İlk 8 hedefte fark +0,0000011 nat
(sayısal yuvarlama düzeyi); son 56'da −1,881. İlk sekiz konumda oluşan
geçmişin etkisi sonradan tüm matrisleri W6 çalıştırınca tamamen silinmiyor:
son 56 hedefte adaptif NLL 3,090; en baştan W6 kontrolde 2,574.
Bu iki değer tek başına hangi katmanın veya K/V bileşeninin sorumlu
olduğunu saptamaz. Bunlar kısa pencerelere ait sonuçlar, tam WikiText PPL
veya sıfırdan yeni bir veri kümesi değildir.

| Pencere, çalışma sırası | Kip | Başlatma → ilk tahmin (s) | Hazır model → ilk tahmin (s) | Sonraki 3 adımın medyanı (s) |
|---|---|---:|---:|---:|
| 0, ilk | Sabit W4 | 40,374 | 8,050 | 2,864 |
| 0, ikinci | Adaptif | 42,484 | 10,126 | 4,694 |
| 31, ilk | Adaptif | 42,523 | 10,107 | 4,685 |
| 31, ikinci | Sabit W4 | 40,433 | 8,083 | 2,864 |

İlk 8-konum geçişi iki kolda da **3.795.845.120 B**. Sıcak geçişlerde
doğrudan disk W4 için **2.150.092.800 B**, adaptif için **4.048.015.360 B**;
ağırlık H2D sırasıyla 3.440.828.416 ve 5.294.946.304 B. Native tahsilat,
dönen bayt, Linux blok okuması ve manifest hesabı her adımda eşleşti.
İki kip × iki pencere × 19 konumda tüm logitler bağımsız yoğun referansla
tolerans içinde; **76/76 argmax aynı**, en büyük mutlak fark 0,00004578.
Bu süreler gerçek model adımlarınındır; 2.048 kalite hedefinin tümü native
yolda ölçülmüş değildir.

**Karar:** Adaptif yolu isteğe bağlı tut. Bu gözlemde sabit W4'e karşı
kalite kazanmak için daha çok SSD ve H2D kullanıldı; yaklaşık 1,64× sıcak
gecikme bedeli var. Q4_K_M'nin bu veride daha düşük PPL vermesi ve
[önceki sınırlı karşılaştırmalar](CONSTRAINED_W6.md) nedeniyle rekabet
üstünlüğü iddia etmiyoruz. Bu 32 pencere artık yeni test verisi sayılmaz.

### Eşit baytlı takip deneyinin yapılabilirliği (ölçüm sonucu değil)

Sabit W4, 4 GiB tavanın tamamını kullanmaz. Dolayısıyla adaptif karşısında
yenilmesi, residual'ların *daha iyi yere* harcandığını tek başına göstermez.
Bu ayrımı sınamak için aynı manifestten hesaplanabilir bir karşılaştırma var:
32 katmandaki K ve V projeksiyonlarının üçüncü aşaması toplam 64 matris ve
73.400.320 hizalı bayttır. Sekiz grup geçişinde bu aşamaları son gruptan
ilk gruba taşımak, ilk geçişi 3.869.245.440 B, son geçişi 3.974.615.040 B
yapar. Aradaki altı geçiş değişmez. Her geçiş hâlâ 4 GiB altında ve
dizi toplamı iki yerleşimde de **32.131.952.640 B**'dir. Bu hesap seçici,
yalnız base tutan aynı önbelleği varsayar. Kalite/hız kazancı veya native
destek kanıtı değildir. [Daha önceki KV müdahalesi](MISTRAL_KV_INTERVENTION.md)
erken hassasiyet artışının bazen zararlı olabildiğini gösterdi; bu yüzden
aday önce ayrı kalibrasyon metniyle sınanmalıdır.

## Tekrar çalıştırma

Model indirmesi gerekmez. `PILOT` doğrulanmış Mistral kökü (`assets`, `full`);
`OLD` [önceki sekiz pencerenin](MISTRAL_HELDOUT_QUALITY.md) `protocol/ids.npy`
dosyası, `DATA` aynı validation parquet'idir. `LIB` [okuma kotası desteğiyle
test edilmiş](ALIGNED_READ_LIMIT.md) kütüphane, `PY` Ubuntu pilot Python'ı.
`OUT` yeni özel sonuç dizini; `R`, [özel model kopyasını içeren](CONSTRAINED_W6.md)
0700 izinli `harpq-budget.XXXXXX` dizini. Başka bir kullanıcının veya iş
yükünün model dosyası üzerinde soğuk cache hazırlığı yapmayın.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$PY" scripts/read_budget_quality.py freeze --pilot "$PILOT" --data "$DATA" \
  --previous "$OLD" --out "$OUT/inputs"
for mode in original w4 adaptive w6; do
  "$PY" scripts/read_budget_quality.py score --pilot "$PILOT" --library "$LIB" \
    --inputs "$OUT/inputs" --mode "$mode" --out "$OUT/$mode" || exit 1
done
run_teacher() {
  systemd-run --user --quiet --wait --pipe --working-directory="$PWD" \
    -p MemoryMax=4G -p MemorySwapMax=0 -p RuntimeMaxSec=240s \
    /usr/bin/env PYTHONPATH=src "$PY" scripts/budget_scope.py \
    --root "$R" --ids "$OUT/inputs/ids.npy" --library "$LIB" --arm harp \
    --host-gib 4 --cache-ram-mib 1280 --compact-ram --sources stage \
    --sample-index "$1" --teacher "$2" --name "$3"
}
run_teacher 0 w4 frontAw && run_teacher 0 adaptive frontAa && \
  run_teacher 31 adaptive frontBa && run_teacher 31 w4 frontBw
# L: sabit, CUDA etkin llama.cpp b6000 checkout ve build kökü (PROMPT_SCALING.md).
g++-12 -O3 -std=c++17 scripts/llama_prefix_control.cpp -I "$L/llama/include" \
  -I "$L/llama/ggml/include" -L "$L/llama-build/bin" -Wl,-rpath,"$L/llama-build/bin" \
  -lllama -lggml -o "$OUT/score-control"
for mode in q4_k_m q6_k; do
  case "$mode" in q4_k_m) gguf="$R/fixtures/q4.gguf";; q6_k) gguf="$R/mistral-q6_k.gguf";; esac
  "$PY" scripts/read_budget_gguf.py --inputs "$OUT/inputs" --exe "$OUT/score-control" \
    --mode "$mode" --gguf "$gguf" --out "$OUT/$mode" || exit 1
done
"$PY" scripts/audit_read_budget_quality.py --quality "$OUT" --root "$R" \
  --library "$LIB" --output "$OUT/audit.json"
```

Tam kanıt arşivi mevcutsa yalnız son komutu yeni bir çıktı yoluyla çalıştırın.
Denetleyici hedef kayıplarını 32.000 logitin tamamından NumPy/FP64 ile yeniden
hesaplar, örnekleri ve dosyaları SHA-256 ile bağlar, native geçişleri
manifest, Linux blok sayacı, GPU istemci sınırı ve yoğun referansla karşılaştırır.

Ubuntu: `/home/ilkergalipatak/harpq-frontier.JjUrQ1`; dört native koşu
`/home/ilkergalipatak/harpq-budget.Vff0L5/front{Aw,Aa,Ba,Bw}`.
Kaynak `f211838`, dondurulmuş ID SHA-256
`f1afecebeff529f1a368cb1622af109b7dcf11bec927f44043d00a08cc9f5f09`.
Temiz checkout'tan derlenen GGUF kontrolü aynı binary'yi verdi, temiz
denetim ilk raporla bayt bayt eşleşti: `clean-audit.json` SHA-256
`3d0e1e338839fd16cfba9cc8616e682af8bd7153c59c2aa4f0f0ce17e5111529`.
Eski 8×128 Q6_K denetiminin logits SHA-256 değeri de değişmedi
(`7fadf33e39e386771b52d550be73eb7ce52cc4bd90c2913be86e1479068903e6`).
Mac/Ubuntu: 330 Python testi, smoke ve iki golden geçti. Üretim CUDA
kütüphanesi değişmedi. Ağırlık, büyük logits ve ham ölçümler Git dışındadır.
