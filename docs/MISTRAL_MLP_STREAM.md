# Ayrılmış kalite adayını canlı Mistral hattına bağlama

[Ayrılmış kalite kapısı](MISTRAL_MLP_CONFIRM.md) geçtikten sonra, çekirdek
ve mevcut dört pack dosyası değişmeden, ilk gereksinimde katman/matris
prefix'ini seç. Bütün model veya W8 RAM'e/GPU'ya yüklenmez. Standart W6
zaten sığıyorsa gate/up/down W4/W6/W8; sığmıyorsa standart seçim korunur.
Ek W8 aşaması bulunmuyorsa çalışabilen standart W6'nın üzerine zorlanmaz.
Geriye kalan bütçeyle fazladan katman yükseltilmez. Bu yalnız doğrulanmış
paket ve base-only cache içindir. Aktif KV GPU'da kalır.

**Önce sabitlenen test:** ayrılmış panelin ilk penceresinin ilk 10 konumu.
İlki sekiz konumluk prefill; sonra GPU KV'ye eklenen birer gerçek korpus
tokenı. Üretilmiş on token değil, aynı geçmişte karşılaştırılabilir on
sonraki-token skoru. 2/4 GiB no-swap cgroup, 2560 MiB MPS sınırı,
1152 MiB GPU paket cache, sırasıyla 256/1280 MiB RAM paket cache,
mevcut satır embedding ve dilimli çıkış ağırlığı; üçünün ortak
hizalı okuma tavanı geçiş başına 4 GiB. Standart ve aday her bütçede
ayrı soğuk süreçlerde A/B ve B/A. Diske KV yazılmaz; varsayılan değişmez.

- Her geçişte 224 gerçek projeksiyonun kimliği ve talep ettiği aşama,
  GPU üzerinde 32 K/V çifti ve sıfır fallback; tüm 10×32.000 skor
  bağımsız yoğun referansa `atol=rtol=.002` ve her argmax aynı.
  Geniş bütçede hazır ayrılmış skorlar; darda ayrıca saf W4 referansı.
- 2 GiB'de iki yol da W4; 4 GiB'de ilk geçiş W4, sonraki iki adımda
  standart W6 ve aday matris dağılımı. Soğuk trafik eşit. Karşılaştırılabilir
  her sıcak aday adımında hizalı paket okuması **10.485.760 B** ve
  istek sayısı **1.536** azalmalı. Gerçek H2D'yi ayrıca say; SSD
  kazancını H2D kazancı sayma. Ek embedding/head ve süreç I/O'sunu ayır.
- Süreler senkronize host saatiyle tek ileri geçiş için; işlem süresi,
  kurulum ve serbest metin üretim hızıyla karıştırma. İki ters sıra
  sadece işlevsel pilot; daha hızlı model veya Q4_K_M üstünlüğü ilan etme.

## Sonuç: canlı paket yolunda doğrulandı

Ubuntu 24.04, RTX 4090/SM89, sürücü 580.178.04, Torch 2.7.1+cu126, Samsung 980 PRO/ext4,
kanonik paket çekirdeği `d096ba0f…`. Batch=1, her koşuda bağımsız süreç,
dosyalar soğuk, ek ısınma yok; ilk sekiz konum birlikte, sonraki ikisi
birer konum. MPS tavanı 2.560 MiB; iki host bütçesinde swap kapalı.
Tüm 8 koşuda 224 projeksiyon/geçiş istenen hassasiyette çalıştı; KV GPU'da
kaldı, fallback yok. Her tekrar kendi referansının 10 argmax'ını da buldu.
Her bir koşudaki 320.000 skor için en büyük mutlak hata **0,00004387**.

| Sıcak tek konum, aynı geçmiş | 2 GiB: standart ve aday | 4 GiB: standart | 4 GiB: aday |
|---|---:|---:|---:|
| Hizalı projeksiyon okuması (B) | 2.649.415.680 | 3.795.845.120 | 3.785.359.360 |
| Embedding ve çıkış dahil hizalı okuma (B) | 2.911.580.160 | 4.058.009.600 | 4.047.523.840 |
| Mantıksal paket isteği | 23.552 | 35.328 | 33.792 |
| Projeksiyon H2D (B) | 2.852.505.600 | 4.706.623.488 | 4.706.592.768 |

İlk geçiş iki yolda da W4 ve toplam 4.058.148.864 B. Darda bütün
skor dizileri yollar arasında bit düzeyinde aynı. Geniş bütçedeki dört
eşlenik sıcak adımın her birinde tam 10 MiB daha az hizalı SSD talebi,
ama H2D'de yalnız 30 KiB düşüş vardı. Paket isteği sürücü/NVMe komutu
sayısı değildir. Senkronize sıcak geçişler geniş bütçede standart
4,540–4,548 s, aday 4,370–4,395 s: tek geçmiş, dört sıcak ölçüm/kol;
genel token hızı sonucu değil. Açılış ve raporlama bu saatin dışında.

Kaynak `2b65ef1`, Ubuntu `harpq-mlp-stream.bm5eL6/study`, bağımsız
W4 referansı `c4b795f3ef2c44a43dcba457ab0725e6a2ebbfe4de3511195ba08c3a8b800bd3`;
`audit.json` SHA-256 `c659897f20d16a51a5345fe23b2f1ddb57d2c9be65f3ced858b1a5b4bb5ff1a9`.
Yeniden üretim (yalnız mevcut dosyalar, çıktı dizini yeni olmalı):

```sh
bash scripts/mlp_stream_pilot.sh "$PY" "$MLP_HOLDOUT" "$PACKET_KERNEL_ROOT/study" \
  "$ROW_INDEX" "$SEALED_HEAD" "$NEW_STUDY"
```

Metin üretiminde isteğe bağlı `--redistribute-mlp-w6` aynı kabul kuralını
kullanır; olağan W4 veya W6 seçimi varsayılan kalır. Bayrak yalnız tek istekli
`mistral-repaired`, `--eligible-prefixes 2 3`, 4 GiB birleşik okuma tavanı,
doğrulanmış satır/başlık kaynakları ve iki sınanmış cache yerleşimiyle çalışır.
`read_steps` her adımın fiilen ödenen okumasını verir; karma adımda
`prefix=null, policy=gate4_up6_down8`. Katman yayma ile birleştirilemez.

```sh
# Ubuntu: doğrulanmış varlıkları kullanır, ağdan ağırlık indirmez.
# Tam 2/4 GiB host ve MPS sınırlarını ölçmek için aşağıdaki kapsamlı pilotu kullan.
HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts "$PY" scripts/generate_packed.py \
  --model mistral-repaired --assets "$REPAIRED_FIXTURES" \
  --library "$PACKET_KERNEL_ROOT/study/canonical/native/cuda/libharpq_torch_projection.so" \
  --cache-mib 1152 1280 --compact-ram --extent-reads \
  --trusted-demand-sha256 5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430 \
  --embedding-row-index "$ROW_INDEX" --stream-output-head "$SEALED_HEAD" \
  --eligible-prefixes 2 3 --aligned-read-budget-bytes 4294967296 --redistribute-mlp-w6 \
  --prompt "The sky is" --max-new-tokens 4 --stream

# İki ayrı cgroup/MPS koşusu + bağımsız yoğun doğrulama; önceki deneyi ezmez.
bash scripts/mlp_stream_pilot.sh "$PY" "$COMPLETED_NATIVE_STUDY" "$PACKET_KERNEL_ROOT/study" \
  "$ROW_INDEX" "$SEALED_HEAD" "$NEW_TEXT_STUDY" --text
```

**Gerçek serbest üretim kontrolü geçti:** kaynak `72c0250`. İki ayrı
RTX 4090 sürecinde de `The sky is` girdisinin devamı dört tokenla
`the limit for the` oldu (ID: 272, 3607, 354, 272). Her biri önceki
çıktısını sonraki adımın girdisi olarak kullandı. Ayrı yoğun referans
KV veya paket kernelini kullanmadan her bütçenin kendi hassasiyet geçmişini
yeniden hesapladı; her iki koşunun dört seçimi de eşleşti. Bu **aynı
kuantize ağırlıklara** karşı uygulama kontrolüdür, özgün modelle kalite
eşliği değildir. Ubuntu `harpq-mlp-stream.bm5eL6/text/text-proof.json`
SHA-256 `677b7cda05f7fabca14d23b62c3a4048e1abdbe9576066cc733fc9e98e7e1d94`.
