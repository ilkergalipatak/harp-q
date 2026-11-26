# Mixtral blok 0: V/O residual paketlerinin saklı girdi deneyi

**26 Kasım 2026, RTX 4090: iki aday da pilot eşiğini geçti.** W4'te 48 konumun
10'unda BF16'dan farklı uzman kümesi seçildi. Yalnız V ve O'yu W6'ya çıkarınca
6, W8'e çıkarınca 1 uyuşmazlık kaldı. Uzman matrisleri hep W4'tü; yeni shard
indirilmedi. Bu, [önceki nedensel deneyin](MIXTRAL_ROUTER_CAUSES.md) öngörüsünün
ayrı girdilerde, gerçek residual paketleriyle sınanmasıdır.

| Ölçüm (ısınma hariç) | Düz W4 | V/O-W6 | V/O-W8 |
|---|---:|---:|---:|
| BF16 ile aynı **sıralı** uzman çifti / 48 | 34 | 40 | 46 |
| Yalnız sıra değişti / 48 | 4 | 2 | 1 |
| Uzman kümesi farklı: prefill / 36 | 10 | 6 | 1 |
| Uzman kümesi farklı: decode / 12 | 0 | 0 | 0 |
| W4'e göre düzeltilen / yeni bozulan konum | – | 7 / 3 | 9 / 0 |
| Attention / uzman doğrudan okuma (MiB) | 525 / 6.478,75 | 656,25 / 6.752,50 | 787,50 / 6.661,25 |
| Toplam doğrudan okuma (MiB) | 7.003,75 | 7.408,75 | 7.448,75 |
| W4'e göre toplam ek trafik | – | +405 MiB (%5,78) | +445 MiB (%6,35) |
| Kaynağa göre blok çıkışında ortalama bağlam-başı göreli L2 hatası | 0,274 | 0,216 | 0,188 |

**Kazancın yeri:** 12 decode konumunda üç politikada da uzman kümesi BF16 ile
zaten aynıydı; her birinde yalnız bir konumun sırası tersti. Dolayısıyla bu
panelde kesin olarak iyileşen ölçü **prefill uzman seçimi**. W8'in kalan tek
küme farkı dördüncü bağlamın ilk konumuydu: BF16 `[2,1]`, V/O-W8 `[2,0]`.
[Tüm 48 konumun BF16 ve üç JIT çifti](MIXTRAL_VO_POSITIONS.tsv).

**Faturayı ne oluşturdu?** 24 ölçülen ileri geçişte W6/W8 için ek V/O
paketleri sırasıyla 131,25 / 262,50 MiB tuttu. Uzmanlar hiç yüksek bite
çıkarılmadığı halde, prefill'deki seçili uzmanların birleşimi değişince
uzman paketleri de net 273,75 / 182,50 MiB arttı. Tek başına ek
precision baytlarını saymak sistem maliyetini eksik göstermiş olurdu.
W4/VO6/VO8 için 44.736 / 47.424 / 47.808 ölçülen doğrudan istek doğrulandı
(ısınma da ayrıca doğrulandı ama bu sayılara girmedi).

| Blok 0 süresi, üç ayrı turdaki 12 bağlam medyanları (ms) | Düz W4 | V/O-W6 | V/O-W8 |
|---|---:|---:|---:|
| Prefill (3 konum birlikte) | 547,68 / 549,16 / 550,59 | 619,19 / 621,58 / 623,92 | 567,51 / 572,85 / 572,84 |
| Decode (1 konum) | 280,29 / 280,37 / 280,68 | 288,07 / 289,30 / 289,80 | 298,40 / 302,20 / 303,57 |
| W4'e göre decode artışı | – | %2,77 / %3,18 / %3,25 | %6,46 / %7,79 / %8,16 |

W6'nın prefill medyanı bu panelde W8'den **daha yüksek** çıktı; bunlar farklı
uzman rotalarıyla yapılan ölçümlerdir, aynı işi yapan iki kernelin hız kıyası değildir.
İzli/izsiz kolların tüm hidden, router, top-2, K ve V çıktı hash'leri ve
paket sayaçları aynı. Her adayın JIT sıralı top-2'si kendi bağımsız yoğun
kuantize referansına 48/48 eşit; tüm tensör elemanları tolerans içinde
(en büyük mutlak fark ≤7,63 × 10⁻⁶, ısınma dahil).

**Karar:** Ön kayda göre daha az ek bayt kullanan V/O-W6 bir sonraki deneyde
birincil aday; V/O-W8 daha güçlü rota uyumu sağlayan karşılaştırma kolu.
Hiçbiri varsayılan olmadı. Sonraki soru: yeni ve daha uzun bir decode panelinde,
her adımda ek paket okumak yerine yalnız prefill'de V/O'yu yükseltmek yeterli mi?
Karşılaştırmada gerçek KV geçmişi korunmalı. Tam Mixtral, dil kalitesi,
uçtan uca token/s, soğuk başlatma veya başka GPU için sonuç çıkarılmadı.

## Ön kayıt ve karar ölçütleri

Ön kayıt (sonuçlar görülmeden): kaynak önceki çalışmayla aynı ilk shard ve doğrulanmış
paketler. WikiText-2 **test** bölümünden önceden sabitlenmiş altı sayısal istemin
her birinde [0:4] ve [8:12]. Böylece 12 bağlam, 48 konum; eski Mixtral validation
panelinden hiçbir dört-ID dizisi kabul edilmez. Aynı tokenizer ID'leri Mixtral embedding'iyle
eşlenir. İlk istemin [12:16] kesiti yalnız ısınma içindir; hiçbir ölçüye dahil edilmez.

- Kontrol: tüm projeksiyonlar W4. İki aday: yalnız value (V) ve attention çıkışı (O)
  W6 veya W8; Q/K ve sekiz uzmanın her biri W4. Gate/norm/embedding değişmez.
- Özgün BF16 blokta gerçek BF16 hesapla 3 prefill + 1 decode; KV her bağlamda sıfırlanır.
  Her aday ayrı FP32 yoğun kuantize oracle'a (tek 4-konumlu geçiş), sonra gerçek
  3+1 JIT çıktısına karşı sınanır. Tüm top-2 çiftleri tam, hidden/router/K/V tüm
  elemanları atol=rtol=0,002 içinde olmalı. BF16 eşitliklerinde CUDA'nın seçimi korunur.
- Doğrudan okuma izinde sıra, inode, ofset ve uzunluk yoğun oracle'dan türetilen
  projeksiyon/aşama planıyla uyuşmalı. Uzman ve attention baytları ayrı. İki açık
  uzman oturumu, sıfır isteğe bağlı ağırlık cache'i, GPU'da aktivasyon ve KV.
- Gecikme: izleme kapalı kütüphane, ayrı süreçler; bir ısınma bağlamından sonra
  her kolda aynı 12 bağlam. Üç tur W4/VO6/VO8, VO6/VO8/W4, VO8/W4/VO6.
  CUDA senkronize duvar saati: rotary dahil decoder blok çağrısı; kurulum,
  kanıt toplama, KV kontrolü ve çıktı kopyaları hariç. Her turda prefill ve decode
  medyanı ve W4'e göre eşlenmiş tur farkı. Saat farkı tam-model token süresi değildir.
- İlerleme kararı (her aday bağımsız): 48 konumda en az **4 net daha az** BF16
  uzman-kümesi uyuşmazlığı, toplam hizalı paket baytı artışı **en çok %15**,
  üç turun **her birinde** medyan decode gecikme artışı **en çok %15** ve tüm
  doğruluk denetimleri. Bu bir pilot elemesi; dil kalitesi veya rakibe üstünlük değil.
  Elenen aday bu örneklerde ayarlanmaz. İki aday da geçerse daha az ek bayt gerekene
  öncelik verilir. Varsayılan kuantizasyon politikası değişmez.

## Aynı koşuyu yeniden üretme

Ubuntu / RTX 4090 (SM89), sürücü 580.178.04, CUDA toolkit 12.0.140, Torch
2.7.1+cu126 / Transformers 4.51.3, Samsung 980 PRO / ext4. Batch 1,
deterministik FP32 paket hesabı, TF32 kapalı. Süreler bir isteğin tamamı
değil, batch 1'de blok 0 çağrılarıdır. İstemler arasında KV sıfırlanır,
iki uzman oturumu süreç boyunca açık kalabilir. Dosya sistemi veya SSD'nin
soğuk olduğu varsayılmaz; hizalı O_DIRECT istek baytları NAND yazma/okuma
sayacı veya tüm süreç disk trafiği değildir. Uzman olmayan gate, normlar
ve bu deneyde önceden hazırlanan giriş embedding'leri ağırlık paketi sayılmaz.

```bash
R=/home/ilkergalipatak/harpq-vo-prefix.f31DHi
OLD=/home/ilkergalipatak/harpq-mixtral-first.aV9Pq2
P=$OLD/demand-check/package
IDS=/home/ilkergalipatak/harpq-mistral-quality.15MQVA/protocol/ids.npy
PROMPTS=/home/ilkergalipatak/harpq-blind.C4RI7z/inputs/prompts.npy
B=/home/ilkergalipatak/harpq-expert-packet-auth.a5Vzzl/bridge/build
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
cd "$R/audit-src"
NEW=$(mktemp -d /home/ilkergalipatak/harpq-vo-repeat.XXXXXX)
bash scripts/mixtral_vo_run.sh "$NEW" "$P" "$OLD/model-00001-of-00019.safetensors" \
  "$IDS" "$PROMPTS" "$B/trace/native/cuda/libharpq_torch_projection.so" \
  "$B/fast/native/cuda/libharpq_torch_projection.so" > "$NEW/workers.log"
"$PYTHON" scripts/audit_mixtral_vo.py --root "$NEW" --package "$P" \
  --prompts "$PROMPTS" --old "$IDS" --out "$NEW/audit.json"
```

Yalnız kayıtları yeniden denetlemek için son komutta `--root "$R"` ve
daha önce kullanılmamış bir çıktı yolu verilir; yeniden CUDA çalıştırılmaz.
Yeni zamanlama koşularının milisaniye veya rapor hash'inin aynı olması beklenmez.

Ön kayıt `a855709`, RTX çalıştırıcı `7cde47b`, denetleyici `336fe6c`.
İki çevrimdışı denetimde de rapor SHA-256
`ec436e6f13392ec2a175b0d58dda8419213af6d36cf27bed4709b6a2c8c96675`;
girdi makbuzu `d424f8bc550b70c3bc6fd5e2e6851cef94cfa78556ea5af291b7bad7c549696e`.
577 Python testi hem Mac hem Ubuntu'da geçti. Mac CPU build, golden ve smoke
kontrolleri de geçti; Linux/CUDA'ya özgü native testler Mac'te açıkça atlandı.
