# Gerçek Mixtral blok 0: 16 ayrı bağlamda paket seçimi

**26 Kasım 2026, RTX 4090 — iki denetim de dört hassasiyette geçti.**
64 farklı giriş konumu her hassasiyette tekrarlandı (256 konum–hassasiyet
karşılaştırması). Tüm 128 ileri geçişte uzman ağırlığı okumaları o geçişin
router seçimleriyle sınırlı kaldı. Tüm panel boyunca sekiz uzmanın her biri
her hassasiyette en az bir kez seçildi; tek bir decode adımında ise yalnız iki
uzman gerekti. Üç konumlu prefill'in birleşimi 3–5 uzman arasında değişti.

| Hassasiyet | Kuantize referansla sıralı top-2 | En büyük hidden mutlak farkı | Doğrulanan doğrudan paket okuması¹ | Özgün BF16 ile sıralı top-2 |
|---|---:|---:|---:|---:|
| W2 | 64/64 | 3,577 × 10⁻⁶ | 29.632 | 18/64 |
| W4 | 64/64 | 8,584 × 10⁻⁶ | 60.992 | 39/64 |
| W6 | 64/64 | 6,676 × 10⁻⁶ | 92.352 | 51/64 |
| W8 | 64/64 | 8,584 × 10⁻⁶ | 121.984 | 57/64 |

¹ Attention dahil, SSD'den talep edilen hizalı paket sayısı. **304.960**
okumanın tamamı doğrulandı. Toplam 50.076.057.600 B doğrudan okumanın
46.406.041.600 B'ı uzman paketleriydi. Her hassasiyette ayrıca **0 B**
senkron pack taraması ölçüldü. Bu, “sıfır disk okuması” değildir; indeks,
manifest ve doğrulama tabloları da okunur. Ağırlık H2D sayacı toplam
48.960.180.480 B bildirdi. H2D, NAND veya gecikme ölçümü değildir.

Kuantize referansa göre router, K ve V için dört hassasiyetteki en büyük
mutlak farklar sırasıyla 1,789 × 10⁻⁶, 1,908 × 10⁻⁶ ve 7,451 × 10⁻⁸
(yukarı yuvarlandı). Sağdaki sütun başka bir bulgu: W8'de dahi 7 konumun
sıralı uzman çifti özgün kaynaktakinden farklı. Ortalama bağlam-başı
hidden göreli L2 hatası, **özgün** çıktıya göre W2/W4/W6/W8'de
0,734 / 0,286 / 0,133 / 0,071 oldu. Tek blokta, bu kısa girdilere ait
sonuçlardır; tam model üretimi, dil kalitesi ya da hız üstünlüğü değiller.

## Neyi sınadık?

[Önceki dört konumluk test](MIXTRAL_PRETRAINED_BLOCK0.md) aynı ilk shard'ın
tek girdisiydi. Bu kez WikiText-2 raw validation'dan gelen mevcut, SHA-256'sı
sabit [sekiz ID penceresinin](MISTRAL_HELDOUT_QUALITY.md) her birinden
sıfır tabanlı `[16:20]` ve `[80:84]` kesitlerini aldık. Böylece 16 farklı
dizi, toplam 64 konum ve 49 farklı token kimliği elde edildi. Kesitler uzman
seçimlerini görmeden sabitlendi; sonradan örnek eklenmedi veya çıkarılmadı.
Bunlar daha önce Mistral tokenizer'ıyla kaydedilmiş sayısal girdilerdir.
Bu deneyde yeniden tokenizasyon yapılmadı; embedding'ler **Mixtral'in**
doğrulanmış BF16 tablosundan alındı. Yeni shard ya da veri indirilmedi.

Her W2/W4/W6/W8 koşusunda ayrı çıkarım ve yoğun referans süreçleri, aynı
64 embedding satırını ve aynı kuantize ağırlıkları kullandı. Referans her
dört konumu FP32 yoğun ağırlıklarla tek nedensel geçişte işledi. HARP-Q ise
önce üç satırı birlikte, sonra dördüncüyü GPU'daki önceki KV ile işledi
(`demand-stage` ve `--protect-current`). Girdiler sabit; model yeni token
üretmedi. Her bağlam yeni KV ile başlar. Bir hassasiyet sürecinde iki açık
uzman oturumu bağlamlar arasında yeniden kullanılabilir; isteğe bağlı GPU/RAM
ağırlık cache'i sıfırdır. Attention, gate, normlar ve metadata'yı
“yalnız seçili uzman ağırlıkları” iddiasına dahil etmiyoruz.

## İki bağımsız denetim

1. Paketli son hidden, router skorları, K ve V tensörlerinin **her elemanı**
   yoğun kuantize referansla `atol=rtol=0.002` içinde olmalı. Her konumda
   sıralı ilk iki uzman tam eşit olmalı. Kuantize edilmemiş özgün bloğun
   BF16 ağırlıklarını FP32 aritmetikle çalıştıran üçüncü süreç ayrı bir
   karşılaştırmadır; onunla eşitlik kernel doğruluğu eşiği değildir.
2. Her bağlam–geçiş için beklenen paketi **yoğun referansın** seçtiği
   uzmanlardan ve doğrulanmış v2 indekslerinden çıkardık. Üç başlangıç
   konumu için seçilenlerin birleşimi, son konum için yalnız o konumun çifti
   geçerli. Her başarılı `O_DIRECT/io_uring` isteğinin gerçek aygıt, inode,
   ofset, hizalı uzunluk ve sırası beklenenle eşleşmeli. İstekler bağlam ve
   ileri-geçiş işaretleri arasındadır; eşit toplam bayt yeterli değildir.
   Ayrıca her hassasiyette ayrı `strace` kaydı senkron pack okuması ya da
   eşlemesi olmadığını ve beklenen SHA tablolarının okunduğunu denetler.
   Yoğun referans ve çevrimdışı hazırlık bu izde **yer almaz**.

Her hassasiyette ilk bağlamın decode kaydında, seçilen bir uzmanın gerçek
paket inode'unu, seçilmemiş bir uzmanın aynı ofset ve uzunluktaki inode'uyla
**bellekte** değiştirdik. Dört müdahalenin dördü de reddedildi. Ham izler
değiştirilmedi. Aynı ham izler CPU'da yeniden denetlendiğinde aynı rapor SHA-256'sı
üretildi: `2e28ccdd4a0b0113f2380aa89518f3b77fad1611f9c2bdb3ff71c1647b98d64b`.
Önceki dört-konumlu kontrolün 20/20 dizi dosyası yeni çalıştırıcıyla da bit
düzeyinde aynı kaldı. 569 Python testi hem Mac'te hem Ubuntu'da geçti.

## Ubuntu'da tekrarlama

RTX 4090 / Ubuntu 24.04.4, sürücü 580.178.04, SM89, CUDA toolkit 12.0.140,
Torch 2.7.1+cu126, Transformers 4.51.3; deterministik FP32, TF32 kapalı,
batch=1, Samsung 980 PRO/ext4. Süre ölçümü veya soğuk sayfa garantisi yok.
Seçim kodu `a5d4c6d`, çalıştırıcı `45c3991`, denetleyici `1ad0da0`.
Dosyalar Ubuntu'da mevcut; model paketleri ve büyük izler Git dışında.

```bash
R=/home/ilkergalipatak/harpq-mixtral-panel.eBSA4p
OLD=/home/ilkergalipatak/harpq-mixtral-first.aV9Pq2
P="$OLD/demand-check/package"
IDS=/home/ilkergalipatak/harpq-mistral-quality.15MQVA/protocol/ids.npy
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
cd "$R/proof-src"
# Biten deneyi yalnız dosyalardan doğrula; çıktı yolu yeni olmalı.
"$PYTHON" scripts/audit_mixtral_panel.py --root "$R" --package "$P" \
  --ids "$IDS" --output "$R/replay.json"
cmp "$R/replay.json" "$R/panel-audit.json"
```

RTX kısmını da tekrarlamak için boş bir deney kökü oluştur. Aynı kabukta:

```bash
NEW=$(mktemp -d /home/ilkergalipatak/harpq-panel-repeat.XXXXXX)
LIB=/home/ilkergalipatak/harpq-expert-packet-auth.a5Vzzl/bridge/build/trace/native/cuda/libharpq_torch_projection.so
META=/home/ilkergalipatak/harpq-signal.UUfSZJ/mixtral-metadata
SHARD="$OLD/model-00001-of-00019.safetensors"
"$PYTHON" scripts/mixtral_panel_inputs.py "$IDS" "$SHARD" "$NEW/inputs"
bash scripts/mixtral_panel.sh "$NEW" "$P" "$LIB" "$META" "$SHARD" "$IDS"
"$PYTHON" scripts/audit_mixtral_panel.py --root "$NEW" --package "$P" \
  --ids "$IDS" --output "$NEW/panel-audit.json"
```

Panel SHA-256: `75b836b82c1f6554ac40e570c8a03022909a9f926ee5c18ab56349be12ef3170`.
Yeni çalıştırmada süreç kimlikleri ve syscall izi hash'i değişebilir;
aynı ham kaydın tekrar denetiminde rapor birebir aynı olmalı.
