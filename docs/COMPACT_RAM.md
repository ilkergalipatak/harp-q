# Aynı RAM ile daha fazla temel ağırlık paketini tutmak

**Sonuç (25 Kasım 2026).** Ubuntu/RTX 4090'da Mistral-7B-v0.1 W6, aynı
yerleşim bütçesinde, sonraki her token için 555.233.280 B (%12,06) daha az
doğrudan disk okuması yaptı. Dört koşunun 19×32.000 logiti bit düzeyinde
aynıydı. Bu bir RAM yerleşimi değişikliğidir; kuantizer, paket biçimi, ağırlık
hassasiyeti ve GPU kernel'i değişmedi. Dil kalitesi iyileşmesi değildir.

## Nasıl çalışıyor?

Sabit yolda her paket, gerçek uzunluğundan bağımsız 256 KiB yer tutar. Yeni
`--compact-ram` yolu GPU için aynı temel paketleri ayırır. RAM'de kalan
temel paketleri büyükten küçüğe sıralar; eşitlikte matris kimliği ve chunk
numarası belirleyicidir. Paketin mantıksal uzunluğu 64 B katına yuvarlanır.
Sığmayan paket atlanır; küçük paket kalan alana sığabilir. Başta **yalnız
adresler** planlanır. İçerik ilk gerçek istekte SSD'den okunup CRC ve biçim
doğrulamalarından sonra yerini alır. RAM'den gelen paket de doğrulanarak
geçici, sabit boyutlu pinned alana kopyalanır ve GPU'ya gider. SSD hizası
4.096 B olarak kalır. Aktif KV GPU'dadır; residual'lar RAM'e sabitlenmez.
Varsayılan sabit yuvalar ve sıfır-cache modu değişmedi.

## Ne ölçtük?

[Önceki deneyin donanımı, veri kümesi ve bütçe sözleşmesi](CONSTRAINED_W6.md):
RTX 4090, Ryzen 7950X, Samsung 980 PRO/ext4, Ubuntu 24.04.4, sürücü
580.178.04, CUDA toolkit 12.0.140, Torch 2.7.1+cu126. Batch=1, aynı
16 giriş, 8+8 prefill, dört greedy çıktı, ısınma yok. Dört ayrı süreçte
sıra sabit–kompakt / kompakt–sabit. Her koşuda 4 GiB cgroup, swap=0,
2.560 MiB MPS **istemci** tahsis tavanı (pozitif/negatif tahsisle sınandı).
256 MiB GPU + 1.280 MiB normal RAM **paket alanı** bu tavanlarla aynı kavram
değildir. Başlangıçta özel model dosyalarının bellekteki sayfa sayısı sıfır.

| Koşu (sırayla) | Süreç açılışından ilk tokena (s) | Sonraki üç tokenın ayrı gecikmeleri (s) | Her decode tokenında okunan bayt |
|---|---:|---|---:|
| Sabit A | 46,694 | 6,256 / 6,269 / 6,251 | 4.603.248.640 |
| Kompakt A | 46,832 | 5,821 / 5,833 / 5,833 | 4.048.015.360 |
| Kompakt B | 46,723 | 5,819 / 5,832 / 5,835 | 4.048.015.360 |
| Sabit B | 47,030 | 6,270 / 6,274 / 6,291 | 4.603.248.640 |

Manifest hesabı, native direct-read sayacı ve Linux'un sürece atfettiği
`/proc/self/io:read_bytes` 12 decode adımının **her birinde** eşleşti;
bu son sayaç NAND ölçümü değildir. RAM isabeti 5.120 → 8.993; GPU isabeti
1.024'te ve ağırlık H2D **5.294.946.304 B/token** düzeyinde kaldı. Kompakt
RAM'de 1.342.105.664 B doluydu; her iki kol da aynı 1.342.177.280 B alanı
ayırdı. Her servis 4 GiB tepeye ulaştı, OOM kill olmadı. İlk token için
tutarlı hızlanma yok; iki tekrardan servis p95'i çıkarılamaz.

**Doğruluk.** Mistral'da dört koşu aynı `[13,13,13,13]` ID'lerini üretti.
16 prompt konumunun her biri ayrı yoğun W6 referansının argmax'ını verdi
(en büyük logit farkı 0,00006485). Decode dahil tüm çıktılar önceki sabit
yerleşimin dosya özetiyle birebir eşleşti. Aktif KV 4.980.736 B, GPU'da.
Özgün ve Q6_K'nin önceki 1.024-hedef PPL'leri 10,8590 ve 10,8797 iken
HARP-Q W6 12,4062 idi. Aynı 4 GiB zarfındaki önceki Q6_K kontrolünün
üç decode adımı medyanı 0,361 s idi; yeni yol onu geçmedi.

**TinyLlama-1.1B tam model, ayrı deney.** W4, 256/256 MiB paket alanı,
4 giriş, 4 çıktı, 22 katman, geçiş başına 154 projeksiyon. Kompakt yol
`The sky is` girdisine `[278,4046,29889,13]` üretti (devam: `the limit.`
ve satır sonu); çevrimdışı metin CLI'sı da aynı ID'leri verdi.
Yedi konumdaki 224.000 FP32 logit bağımsız
yoğun W4 referansına rtol=atol=0,002 içinde uydu; 7/7 argmax aynı, en büyük
mutlak fark 0,00001431. Decode başına 2.056 RAM isabeti, 268.894.208 B
SSD, 400.625.984 B ağırlık H2D. Bu TinyLlama doğruluk koşusuna Mistral'ın
cgroup/MPS sınırları uygulanmadı.

## Tekrar ve iz sürme

Ölçülen kaynak `c26ed65`. Ubuntu'da inceleme için mevcut veri:

```sh
EXP=/home/ilkergalipatak/harpq-compact.SwNGQu
B=/home/ilkergalipatak/harpq-budget.Vff0L5
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA
T=/home/ilkergalipatak/harpq-st.gKCN4t
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB="$EXP/src/build/cuda/native/cuda/libharpq_torch_projection.so"
cd "$EXP/verified"
PYTHONPATH=src "$PY" scripts/audit_compact_budget.py --root "$B" --quality "$Q" \
  --tiny "$T" --tiny-run "$EXP/tiny" --library "$LIB" --output "$EXP/replay-new.json"
```

Çıktı dosyası yeni olmalıdır. Ham gözlemler `$B/{fixedA,compactA,compactB,fixedB}`,
TinyLlama çıktısı `$EXP/tiny`. Denetim ağ veya GPU gerektirmez. Temiz Git
kopyasından aynı özet SHA-256:
`0a9bcf6e2966e99ba0a0bd293eab8cb01f984c4ab26bcd70bcc448a275d61d91`.
Yeni GPU ölçümü için [geçici servis tarifinde](CONSTRAINED_W6.md#tekrar-ve-iz-sürme)
her seferinde yeni çıktı kullan; yalnız kompakt kolda `--compact-ram` ekle.
Normal kullanımda [üretim komutuna](PACKET_PREFILL.md#kendi-metninle-çalıştırma)
aynı bayrak eklenebilir. Eski bir .so kompakt kolda kullanılamaz.

## Sonraki deney: boş kalmış ayrılmış RAM

Geniş cache'in boş kalması **tek başına** SSD veya hız kazancı değildir.
`scripts/mistral_spare_ram.py NATIVE_STUDY NEW_JSON` onaylı Mistral
indeksinden temel yerleşimi yeniden hesaplar; taban doluluğu ve isabetleri
her iki bütçede gerçek native koşunun sekiz raporuyla eşleşmeden tahmin
üretmez. Yalnız tüm temel paketler GPU veya RAM'e sığdıktan sonra ikinci
2-bit aşamanın paketleri, azalan gerçek boy ve sabit matris/indeks sırasıyla,
ayrılmış RAM'in geri kalanına 64 B hizalı sığdırılır. Kredi hesabı paket
başına 4 KiB hizalıdır. Araç hiçbir ağırlık paketini okumaz, çalışma zamanı
politikasını değiştirmez, gecikme ölçmez.

Uygulama için ayrı koşul: ilk kullanım doğrulanana kadar rezervasyonu isabet
sayma; W2 çıplak taban hesabında W4 paketine kredi verme; birleştirilmiş
SSD okumasını bir RAM isabetinin üzerinden geçirme; reset ve hata sonrası
baytları ayrı sınama. Önce aynı W4/W6 hassasiyetinde sıfır toleranslı trafik
hesabı ve tam sözlük eşliği, sonra ayrı bir AB/BA gecikme karşılaştırması.

**İndeks sonucu (ölçülmüş bir hızlanma değil):** kaynak `20564b9`,
Ubuntu `harpq-mlp-stream.bm5eL6/index-spare.json`, SHA-256
`b2f0de2b05e0a09dd1b75df6fd4756be7108f15c6337fbbc277f37949f53182c`.
11.776 temel paket var. Her iki yerleşimde GPU'da 4.608 temel paket;
dar RAM'de 1.926, geniş RAM'de 7.168 ek temel paket ölçüldü.
Genişte tüm tabanlar tutulduktan sonra ayrılmış 1.280 MiB içinde
343.474.176 B boşluk var. İlk kullanımda doğrulanmış 1.360 ikinci-aşama
paketi burada tutulabilirse, izleyen bir W4+ geçişte **345.419.776 B
(329,42 MiB)** hizalı disk okuması önlenebilir. Bu, tüm ilgili paketlerin
önceki geçişte okunmuş olmasına bağlı. Bu tahmini üreten araç hâlâ yalnızca
indeks okur; ayrı [native uygulama ve RTX 4090 deneyi](SECOND_STAGE_RAM.md#rtx-4090-sonucu)
tahmini iki bütçede de doğruladı.
2 GiB süreçte karşılık gelen öngörü sıfır. RAM isabeti hâlâ H2D aktarımı
gerektireceği için bu baytları PCIe kazancı sayma.
