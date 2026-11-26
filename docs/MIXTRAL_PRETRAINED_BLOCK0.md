# Mixtral-8x7B-v0.1: eğitilmiş ilk decoder bloğu, RTX 4090

**26 Kasım 2026 — iki kontrol de geçti.** Paketli blok dört hassasiyette
bağımsız yoğun kuantize referansla eşleşti. Ölçülen çıkarım sürecinde
seçili olmayan uzman ağırlığı okunmadı. Bu, 32 katmandan **birinin** ve
dört sabit giriş konumunun sonucu; yeni token üretimi veya dil kalitesi ölçümü değil.

Devam deneyi: [aynı paketlerde 16 ayrı bağlam, 64 konum ve her prefix için doğrudan okuma kanıtı](MIXTRAL_BLOCK0_PANEL.md).

## Ne çalıştı?

[Resmî checkpoint'in sabit revizyonundan](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/tree/fc7ac94680e38d7348cfa806e51218e6273104b0)
yalnız `model-00001-of-00019.safetensors` anonim indirildi: **4.892.809.584 B**,
SHA-256 `b43400ce8695edf089a8c276245f670ef0f39e798688e7cf9256636c8f5da053`.
Diğer 18 shard gerekmedi. Sabit config ve indeks, blok 0'ın 31 parametresinin
ve giriş embedding'inin bu dosyada olduğunu doğruladı; bunlar gerçek BF16
ağırlıklar. Çevrimdışı paketlemede 28 projeksiyonun her birinden bir tile,
dört aşamada bağımsız NumPy kuantizerine karşı bit düzeyinde doğrulandı.

Çıkarım, `[1,415,7212,349]` kimliklerinin dört gerçek embedding satırıyla
başladı. İlk üç konum birlikte işlendi; dördüncü konum öncekilerin GPU'daki
KV'sini kullandı. Gate ve iki RMSNorm yerleşik; attention ve uzman
projeksiyonları paketli. İki uzman oturumu, sıfır isteğe bağlı GPU/RAM
ağırlık cache'i. Oturum açılması tüm uzmanı VRAM'e yüklemek değildir.
Paketleme, yoğun referans ve özellikle sekiz uzmanı da çalıştıran pozitif
kontrol **ayrı süreçlerdir**; yalnız-seçili iddiası bunlar için değildir.

## Sayısal sonuç

Bağımsız süreç aynı prefix'i FP32 yoğun matrislere açtı ve dört konumu
tek nedensel geçişte işledi. İki native yürütmede de hidden, router logitleri,
K ve V sonlu ve önceden sabit `atol=rtol=0.002` içinde. **Her prefix'te
4/4 sıralı top-2 tam eşit** (16 konum–hassasiyet karşılaştırması).

| Prefix | Yoğun kuantizeye göre en büyük hidden mutlak farkı | Kuantize edilmemiş BF16 kaynağa göre hidden göreli L2 | Özgün kaynakla sıralı top-2 |
|---|---:|---:|---:|
| W2 | 1,371 × 10⁻⁶ | 0,53193 | 1/4 |
| W4 | 2,265 × 10⁻⁶ | 0,16229 | 3/4 |
| W6 | 2,504 × 10⁻⁶ | 0,18702 | 4/4 |
| W8 | 2,265 × 10⁻⁶ | 0,04205 | 4/4 |

İki referans farklı soruları yanıtlar: hesap yolunun doğru olması, düşük
bitte özgün router ve çıktının değişmeyeceği anlamına gelmez. Bu dört
girdide W6'nın kaynak hidden hatası W4'ten büyüktür; monoton iyileşme yok.

## Hangi uzmanların dosyaları okundu?

W6 prefill'de sıralı çiftler **[1,5], [2,3], [2,3]**; dört farklı uzman.
Decode konumunda **[1,0]**; yalnız iki uzman. Aşağıdakiler byte cinsinden
uzman ağırlıklarının hizalı doğrudan okuması; attention dahil değil.

| W6 | Yalnız seçilenler | Sekiz uzmanı da çalıştıran kontrol | Azalma |
|---|---:|---:|---:|
| Üç prefill konumu | 574.095.360 | 1.148.190.720 | %50 |
| Bir decode konumu | 287.047.680 | 1.148.190.720 | %75 |

Attention dahil W6 decode toplam doğrudan okuması **321.454.080 B**,
ağırlık H2D sayacı **314.218.944 B**. Bunlar NAND sayacı veya süre değildir.
Sekiz-uzman kontrolü yalnız I/O için pozitif kontroldür; bir rakip motor değil.

- Normal seçili yolda 19.456, sekiz-uzman kontrolünde 47.680 gerçek
  `O_DIRECT/io_uring` isteği gözlendi (dört prefix toplamı, attention dahil).
  İki yolun hidden, router, top-2, K ve V kayıtları 20/20 bit düzeyinde aynı.
- Ayrı mühürlü kopyada `demand-stage --protect-current`: bağımsız yoğun
  router'ın her adımdaki seçiminden ve v2 indekslerinden beklenen dizi
  kuruldu. **19.456/19.456** gerçek aygıt/inode/ofset/uzunluk eşleşti.
  Senkron dosya izinde **0 pack okuması / 0 B**, doğrulama tabloları
  **926.928 B**. Manifest ve indeks okumaları bu tablo baytına dahil değil.
  Hiçbir hassasiyette seçilmeyen 4 ve 7 numaralı uzmanlar hiç açılmadı.
  Her kolun başında özel dosya sayfaları soğutuldu; her adım soğuk değildir.
- Negatif kontrol: ham iz değişmeden, bellekte W6 decode sırasında uzman
  1'in bir okuması uzman 7'ninkiyle değiştirildi. Aynı aygıt, ofset (0)
  ve uzunluk (143.360 B) olmasına rağmen 11.051 numaralı kayıt reddedildi.

## Yeniden denetleme

Ubuntu 24.04.4, RTX 4090, sürücü 580.178.04, SM89, G++ 12, CUDA toolkit
12.0.140, Torch 2.7.1+cu126 / Transformers 4.51.3, deterministik FP32,
TF32 kapalı, batch=1, Samsung 980 PRO/ext4. Süre veya throughput kıyası yok.
Çalışan model kodu `9ac9779`, ek kanıt denetleyicisi `541f306`;
567 Python testi Mac ve Ubuntu'da geçti. Büyük dosyalar yalnız Ubuntu'da.

```bash
R=/home/ilkergalipatak/harpq-mixtral-first.aV9Pq2
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB=/home/ilkergalipatak/harpq-expert-packet-auth.a5Vzzl/bridge/build/trace/native/cuda/libharpq_torch_projection.so
cd "$R/proof-src"
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$PY" scripts/audit_pretrained_moe_reads.py --baseline "$R/block" \
  --demand "$R/demand-check" --library "$LIB" --output "$R/replay-demand.json" \
  --receipt-sha d5bb96f3f35d6da017624bf094fceccfd4899b536f9660117cf2d0e56982dd1b \
  --pin 015a29db4224bfff54d266e8405346d1dac76545132bd537e2303e31d99d5882
cmp "$R/replay-demand.json" "$R/demand-proof.json"
```

Çıktı yolu yeni olmalı. RTX pilotunu sıfırdan tekrarlamak için aynı kaynakta
`PYTHON="$PY" bash scripts/mixtral_block_pilot.sh pretrained METADATA FIRST_SHARD "$LIB" NEW_OUTPUT --traffic`.
Yerel metadata: `/home/ilkergalipatak/harpq-signal.UUfSZJ/mixtral-metadata`;
tam shard yukarıdaki deney kökündedir. Yeni dosyaların inode'ları
farklı olacağından yeni iz hash'lerini değil okuma eşleşmesini karşılaştır.

| Ubuntu kanıtı | SHA-256 |
|---|---|
| `block/audit.json` | `37308cbe506e31bfc9f023637721aadf577f0c0fab3e7ccefa9a8199fea57bb6` |
| `block/traffic.json` | `26954e60346923c28d14678e79033842cf317015aeb9f1e1c430b99b7888aec4` |
| `demand-proof.json` | `a089efea370c427b96e780ea97e373022a553849eff0925bc95187f8ec689e93` |
