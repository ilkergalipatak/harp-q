# Mixtral: E6 için başka paketlerden GPU belleği aktarmak

**Sonuç:** Blok 0 uzman 6 (E6) için 72 MiB'yi başka paketlerden karşılamak,
önceki E6-W6 rota kazancını iki yolda da aynen korudu. E6'yı önceki dar
önbellekte W6 çalıştırmaya kıyasla toplam doğrudan ağırlık okuması sürekli
V/O-W6'da %28,93, V/O W6→W4'te %39,86 azaldı. E6'yı W4 bırakmaya göre ise
hâlâ çok daha fazla okuma gerekiyor.

| 24 pencerenin toplamı, bayt | Sürekli V/O-W6 | V/O W6→W4 |
|---|---:|---:|
| E6-W4, aynı bütçe | 822.804.480 | 822.804.480 |
| E6-W6, eski dağılım, aynı bütçe | 14.553.251.840 | 16.562.585.600 |
| **E6-W6, yeni dağılım, aynı bütçe** | **10.343.219.200** | **9.960.488.960** |
| Fark: yeni dağılım − eski E6-W6 | −4.210.032.640 | −6.602.096.640 |
| Fark: yeni dağılım − E6-W4 | +9.520.414.720 | +9.137.684.480 |
| Arşiv: E6-W6, ek 72 MiB ile | 870.645.760 | 870.645.760 |
| Fark: yeni dağılım − ek 72 MiB'li koşu | +9.472.573.440 | +9.089.843.200 |

E6'nın her aşaması bir kez (47.841.280 B) okundu. Son satırdaki farkın
tamamı E3'ün ikinci aşamasının tekrar okunması: E3 temel aşaması her iki yolda
yalnız bir kez, ikinci aşama toplamı ise 199 ve 191 tam aşama boyutu.
Her iki attention grubu, diğer altı uzman ve E6 için **her bir paket
kimliğinin** okuma sayısı ek 72 MiB'li arşivle aynıydı.

| Blok 1'in BF16 ile aynı top-2 kümesini seçtiği konumlar | Sürekli V/O-W6 | V/O W6→W4 |
|---|---:|---:|
| E6-W4 | 556/768 | 530/768 |
| E6-W6, geçmiş sabit | 560/768 (+4) | 531/768 (+1) |
| E6-W6, değişen geçmiş taşınıyor | 569/768 (+13) | 534/768 (+4) |

Eski ve yeni E6-W6 yerleşimleri arasında yalnız özet oranlar değil, ham rota
dosyaları, canlı blok 1 router logitlerinin ve blok 0 uzman girdilerinin
özetleri de birebir aynı. Bu, önceki **E6-W6** kazancının %100'ünün korunmasıdır;
özgün BF16 çıktı müdahalesinin %100'ünün korunması değildir. Tam-model kalite
veya hız sonucu değil.

**VRAM doğrulaması:** Altı koşunun her birinde native rezervasyon 1.342.177.280 B
(1.280 MiB), geçici paket slotları 2.621.440 B, grup başına bildirilen maksimum
cihaz çalışma alanlarının toplamı 3.970.600 B. PyTorch allocator tepe rezervasyonu
54.525.952 B. Her koşuda 792 adım sonu `cudaMemGetInfo` örneğiyle ölçülen
cihaz genelindeki maksimum kullanım da aynı: **3.659.005.952 B (3.489,5 MiB)**.
Bu son değer sürücü/ortamı içerir ve örnekler arası anlık tepeyi garanti etmez.
Aynı maliyette daha az okuma bu panelde doğrulandı; alternatif politikalar için
en iyi donör veya uçtan uca gecikmede kazanç gösterilmedi.

## Karşılaştırma

Bu, [önceki gerçek E6-W6 deneyinin](MIXTRAL_E6_RESIDUAL.md) aynı mühürlü
768 decode konumundaki bellek kontrolüdür. Yalnız blok 0, blok 1 attention
ve blok 1 router çalışır. Metinler sabittir: her biri 6 prefill ve 32
öğretmen-zorlamalı decode konumundan oluşan 24 pencere, batch 1. Her
yerleşim boş paket önbelleğiyle başlar; pencereler arasında ağırlıklar
önbellekte kalır, K/V sıfırlanır. Çalışan K/V hiçbir zaman SSD'ye gitmez.
Sonradan yapılan tek-token kontrolleri için tamamlanmış W4 geçmişinin CPU
kopyası ve güncel W6 blok çıktısı kullanılır; bu kontroller canlı I/O veya
VRAM karşılaştırmasına girmez.

| Paket önbelleği | Eski | Yeni | Değişim |
|---|---:|---:|---:|
| Blok 0 attention | 64 MiB | 50 MiB | −14 MiB |
| Blok 1 attention | 64 MiB | 50 MiB | −14 MiB |
| Blok 0 uzman 3 | 144 MiB | 100 MiB | −44 MiB |
| Blok 0 uzman 6 | 144 MiB | 216 MiB | +72 MiB |
| Diğer altı uzman, toplam | 864 MiB | 864 MiB | 0 |
| **Toplam** | **1.280 MiB** | **1.280 MiB** | **0** |

Her attention için bütün kullanılan Q/K/V/O paketleri en çok
`32×2 + 8×2 + 8×3 + 32×3 = 200` slot ister; önceki 256 slotun 56'sı
boştur. Slot 256 KiB. Donör uzman, değerlendirmedeki 24 pencerenin rota
veya kalite sonuçlarından seçilmedi. Önceki ayrık derinlik panelindeki
sekiz metin ve iki V/O politikası için, prefill sırasında seçilen her uzman
bir kez, decode sırasında ise her seçim bir çağrı olarak sayıldı.
E0…E7 toplamları: 212, 245, 258, **211**, 239,
320, **184**, 231. E6 alıcı olduğu için aday değil. Kalan en küçük sayı
E3'e ait (eşitlikte küçük uzman ID'si). Aynı donör her iki kola uygulandı;
onun FFN hassasiyeti W4 kaldı. RAM ağırlık önbelleği sıfırdır.

Her V/O yolu için E6-W4, eski yerleşimde E6-W6 ve yeni yerleşimde E6-W6
yeniden çalıştırıldı. Ek 72 MiB isteyen eski geniş yerleşim ise tekrar
çalıştırılan bir kol değil, doğrulanmış [önceki arşivdir](MIXTRAL_E6_RESIDUAL.md).
Paket kimliği, ofseti ve hizalı uzunluğu WSL ext4 üzerindeki gerçek
`O_DIRECT` gönderim izinden okunur ve native sayaçlarla eşlenir. Toplamlar
iki blokta **tüm** grupların prefill ve decode ağırlık okumalarını kapsar;
shard doğrulama, metadata ve deney sonrası kontroller hariçtir. Bunlar
SSD'nin NAND telemetrisi veya gecikme ölçümü değildir.

## Tekrar çalıştırma

WSL2, fiziksel GPU 0 / RTX 4090, sürücü 610.88, PyTorch 2.7.1+cu126,
Transformers 4.51.3, eager attention, deterministik FP32, TF32 kapalı.
Deney kodu `e373ec4`, bellek denetimi `fad119f`; yeni shard veya yeni paket gerekmez. [WSL ortam
değişkenleri](MIXTRAL_TOKEN29.md#kanıt-ve-yeniden-üretim) tanımlandıktan sonra:

```sh
py="$r/model-venv/bin/python"
prev="$r/e6-heldout.cn7F3D"
ref="$r/e6-w6.vVtSo2"
work=$(mktemp -d "$r/e6-budget-repro.XXXXXX")
"$py" scripts/run_mixtral_e6_residual.py --lib "$r/build/native/cuda/libharpq_torch_projection.so" \
  --meta "$r/first-shard-rebuild.KTswJZ/meta" --first "$r/assets/model-00001-of-00019.safetensors" \
  --base-package "$r/assets/package" --packs "$d/packs" --prior "$prev/run1" --panel "$prev/panel" \
  --budget-calibration "$d/evidence.sZbn4M" --budget-reference "$ref/run1" --out "$work/run1" \
  >"$work/run1.log" 2>"$work/run1.stderr"
"$py" scripts/audit_mixtral_e6_budget.py --run "$work/run1" --reference "$ref" \
  --packs "$d/packs" --base-package "$r/assets/package" --trace "$work/run1.stderr"
```

WSL kanıtı: `$r/e6-budget.bLIgcR/`. Mac'te küçük JSON kopyası:
`build/e6-budget-bLIgcR/`. Sonuç SHA-256
`ffc48fa2dbbb81aec3e39863aa745028689ca554f56c5c7a0af066c6c04740f2`,
doğrudan okuma izi `c2d88371f87dd9a8e1a184fcde08359c6c869f41d8fca27ee5b869c2f61f2b6c`,
bağımsız denetim `0d81d5cedd81832970f339f93373aa32ce3e3fbb0f2bac3f527818e4d4bcc4fe`.
WSL paket izleri native sayaçlarla eşleşti. Mac doğrulaması WSL'nin rota ve
bellek denetimiyle aynı sonucu verdi. WSL ve Mac'te 621'er taşınabilir test geçti;
Mac'te ayrıca 13 native test geçti, 20 platform testi açıkça atlandı.
