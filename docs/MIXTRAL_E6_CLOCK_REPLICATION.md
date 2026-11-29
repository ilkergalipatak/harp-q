# Mixtral: yeni 768 decode konumunda E6 yerleşiminin tekrarı

**Sonuç:** Önceki 768 konumun hiçbirini kullanmadan ve yeni shard indirmeden,
GPU 0'da iki hassasiyet yolunda da decode okumaları, ortalama ve p95 azaldı.
Eski → yeni yerleşim; baytlar 768 konumun toplamı, süreler ms/decode tokenı:

| Ölçüt | Sürekli V/O-W6 | V/O prefill W6 → decode W4 |
|---|---:|---:|
| Decode doğrudan okuma (B) | 15.165.685.760 → 6.984.826.880 (−%53,94) | 18.131.845.120 → 6.793.461.760 (−%62,53) |
| Ortalama (ms) | 153,30 → 127,56 (−%16,79) | 158,74 → 122,47 (−%22,85) |
| p95 (ms) | 348,86 → 211,67 (−%39,33) | 355,65 → 207,90 (−%41,54) |
| Medyan (ms) | 98,85 → 105,67 | 95,19 → 101,91 |
| Ortalama farkı, yeni−eski (eşlenmiş %95 aralık, ms) | −25,74 [−37,70; −15,03] | −36,27 [−48,25; −25,22] |
| p95 farkı, yeni−eski (eşlenmiş %95 aralık, ms) | −137,19 [−161,74; −120,69] | −147,75 [−160,98; −126,64] |

Turlar ayrı ayrı: sürekli yolda ortalama 153,96 → 129,14 ve 152,65 → 125,98;
geçişli yolda 158,79 → 122,37 ve 158,69 → 122,57 ms. p95 farkları aynı
sırayla −126,76 / −144,66 ve −140,18 / −149,60 ms. Hem ortalama hem p95
iki çalıştırma sırasında da düştü. İlk paneldeki ortalama kazanımları
%8,25 / %13,01, bu panelde %16,79 / %22,85. Medyan her iki panelde de
yükseldi: E6'nın pahalı yeniden okumalarını kaldırmanın getirisi, E3'ün
ek okumalarından büyük; her token hızlanmıyor. Sonuç tam-model üretimine,
başka katmana, iş yüküne veya SSD'ye genellenmez. BF16 kalite ölçümü yapılmadı.

## Sabit tutulan deney

Bu, [ilk decode gecikmesi deneyinin](MIXTRAL_E6_DECODE_CLOCK.md) farklı metinle
tekrarıdır. İlk panelde seçilen verici E3, paket kotaları ve yürütme sırası
yeni tokenlara bakılarak değiştirilmedi. Her iki yerleşimde de blok 0 E6 W6,
diğer uzmanlar W4; değişen, hangi paketin GPU'da kalacak yeri olduğudur.
Toplam GPU paket rezervasyonu 1.280 MiB, RAM ağırlık önbelleği sıfır:
E6 144 → 216 MiB; E3 144 → 100 MiB; iki attention bölgesi 64 → 50'şer MiB.
Diğer uzmanlar 144'er MiB. 72 MiB'nin **44 MiB'si E3, 28 MiB'si attention**.

WikiText-2 raw test'ten, GPU'yu çalıştırmadan önce 24 ayrı metin penceresi
sabitlendi (PCG64, tohum 620295). Önceki 64 ana, 9 derinlik ve 24 ilk
E6 penceresinin koordinatları dışlandı. En az 64 token ara ve eski/yeni
pencereler arasında ortak 12-token dizisi olmaması şartı var. Yeni sözcük
dağarcığı veya eğitim verisinden ayrıklık iddiası değil. Her pencerede
6 token prefill + 32 gerçek, sabit decode girdisi, batch 1. KV her pencerede
yenilenir; uzman ağırlıklarının paket önbelleği pencereler boyunca korunur.

Fiziksel GPU 0 RTX 4090, WSL2 Ubuntu/ext4, sürücü 610.88, PyTorch
2.7.1+cu126; önceki izsiz sm89 kütüphanesi ve aynı yerel model paketleri.
İndirme yok; başka GPU kullanılmaz. Sıra: sürekli eski/yeni, geçişli
yeni/eski, sonra bunun tersi. Her tam koşunun önünde ayrı oturumda bir
6-token prefill ve dört decode ısınması; ölçüm boş GPU paket önbelleğinde
başlar. Host önbelleği zorla boşaltılmaz. Her konumun senkronize duvar
süresine blok 0 attention, seçilen uzmanların SSD/H2D yolu ve hesabı, blok
1 attention ve router top-2 dahildir. Embedding hazırlama, iz yazımı, CPU
doğrulaması, tam model ve örnekleme dahil değildir. Okuma, native sayaçta
hizalı doğrudan dosya okumasıdır; SSD denetleyicisinin NAND trafiği değil.

Birinci ölçüt aritmetik ortalama; p95 her yerleşimin iki turdaki sürelerinin
birlikte 95. yüzdeliği. Her biri için aynı 24 pencereyi iki tekrar ve
32 konumuyla birlikte örnekleyerek 10.000 eşlenmiş bootstrap çekilişi yapılır
(tohum 620294). Fark yeni−eski; iki turda da azalma ve %95 aralığının üst
ucunun sıfırdan küçük olması o gecikme ölçütünü destekler. İki tekrar,
cihazlar/günler arası sistematik oynaklığı örneklemez.

## Okuma kazancı nereden geliyor?

Yeni yerleşimde E6'nın kapasitesine üç aşama da sığıyor. Eski yerleşimde
E6 yeniden seçilince iki aşama, yeni yerleşimde E3 yeniden seçilince bir
aşama tekrar okunuyor (uzman başına her aşama 47.841.280 hizalı bayt).
Soğuk ilk okumalar ve prefill'de birden fazla tokenın aynı uzmanı seçmesi
ayrı hesaba katıldı. Bu açıklama, toplam okuma miktarının yanı sıra
tek tek native sayaç farklarına karşı da sınanıyor.

| Yeni panelde decode sayımı | Sürekli V/O-W6 | V/O W6→W4 |
|---|---:|---:|
| E6 seçilen / E3 seçilen konum | 156 / 140 | 187 / 136 |
| Daha az / eşit / daha çok okuyan konum | 155 / 485 / 128 | 186 / 462 / 120 |
| Daha az / eşit / daha çok okuyan pencere | 20 / 2 / 2 | 22 / 0 / 2 |

Eski ve yeni yerleşimin prefill okumaları iki yolda da sırasıyla
2.545.090.560 ve 1.157.693.440 B. Prefill + decode toplamı sürekli W6'da
17.710.776.320 → 8.142.520.320 B (%54,03 azalma); geçişli yolda
20.676.935.680 → 7.951.155.200 B (%61,55 azalma). Bunlar bir tam geçişin
değerleridir; tekrarlardaki baytlar birbirine eklenmez.

## Yeniden çalıştırma

Sekiz tam geçiş, 6.144 decode süresi, 768 benzersiz decode konumu.
Her yolun eski/yeni yerleşimleri ve iki tekrarı arasında blok 0 uzman
girdilerinin ve blok 1 router logitlerinin özetleri ile sıralı uzman
seçimleri eşleşti. Zorunlu paket okumaları her adımda native sayaçla
eşleşti; tekrarların okuma dizileri aynı. Mac'te eski + yeni dört token
dizisi yeniden denetlendi (en kısa aralık 170 token); sekiz GPU kaydından
üretilen Mac ve WSL değerlendirmeleri bayt düzeyinde aynı. Mac ve WSL'de
626 taşınabilir test geçti; Mac'te 13 native test geçti, 20 platform testi
açıkça atlandı.

WSL kanıtı: `$r/e6-replica.c36EIM/`; Mac: `build/e6-replica-c36EIM/`.
Deney kodu: `afea444`. SHA-256:

- Panel: `268d3f5a27afac418e7057d2c18fedfa167fa0d3e135a914d1ab497d5ab0567a`
- Token dosyası: `e2cc815e74dba3c5a2e4182827e15721830e06da1ead7d4e7f5e50efcc09c859`
- Sonuç: `24b78336cb0a6de4d9d1601a88eaa6b3c495d5f53351f52d6a12f31df4a6e0ba`
- Denetim: `96aba61b8dc5963f3f3dc9ea518c247a7b2c5c40d9cd4dac1efad20f9a503e1e`

[Çevrimdışı WSL ortamında](MIXTRAL_TOKEN29.md#kanıt-ve-yeniden-üretim) proje
kökünden; `d="$r/depth-04.mfd6TV"`, `py="$r/model-venv/bin/python"`.

```sh
dest=$(mktemp -d "$r/e6-replica-repro.XXXXXX")
"$py" scripts/freeze_mixtral_e6_holdout.py "$r/input-recovery.Jcxe4w" \
  "$r/assets/inputs" "$d/new-ids.npy" "$dest/panel" \
  --exclude-holdout "$r/e6-heldout.cn7F3D/panel"
"$py" scripts/run_mixtral_e6_clock.py --replica --panel "$dest/panel" \
  --lib "$r/e6-clock.lqHZpI/libharpq_clock.so" --reference "$r/e6-budget.bLIgcR/run1" \
  --meta "$r/first-shard-rebuild.KTswJZ/meta" --first "$r/assets/model-00001-of-00019.safetensors" \
  --packs "$d/packs" --base-package "$r/assets/package" --out "$dest/run1"
"$py" scripts/audit_mixtral_e6_clock.py "$dest/run1" "$r/e6-budget.bLIgcR/run1" \
  --replica-panel "$dest/panel"
```
