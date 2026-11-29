# Mixtral: blok 0 uzman 6'nın üçüncü residual aşamasının değeri

**Sonuç:** W6 E6, önceki BF16 çıktı müdahalesinin doğrudan net rota
kazanımının sürekli V/O-W6'da **4/17'sini (%23,5)**, W6→W4'te
**1/11'ini (%9,1)** korudu. Kalan farkı yalnız girdiye atfedemeyiz:
önceki müdahale hem temiz girdiyi hem BF16 uzmanı kullanıyordu.
Aynı 768 konumda, yükseltmeyi gerçekten her seçimde
uygulayıp geçmişi taşıyınca net artış sırasıyla 13 ve 4 doğru rota oldu.

| Blok 0→1 yolu | W4 E6 ile doğru | E6 müdahalesi | Düzelen / bozulan | Son doğru | Net doğruluk farkı (%95 aralık), yüzde puan |
|---|---:|---|---:|---:|---:|
| Sürekli V/O-W6 | 556/768 | W6, sabit geçmiş | 6 / 2 | 560/768 | +0,52 [−0,26; +1,30] |
| Sürekli V/O-W6 | 556/768 | W6, canlı geçmiş | 17 / 4 | 569/768 | +1,69 [+0,65; +2,60] |
| V/O W6→W4 | 530/768 | W6, sabit geçmiş | 1 / 0 | 531/768 | +0,13 [0,00; +0,39] |
| V/O W6→W4 | 530/768 | W6, canlı geçmiş | 6 / 2 | 534/768 | +0,52 [−0,13; +1,30] |

Aralıklar 24 metin penceresini eşlenmiş olarak geri koyarak 10.000 kez
örnekler (tohum 620292); bağımsız token varsaymaz. Korunan net kazanım,
aynı hataların düzelen kısmı değildir: tek-token karşılaştırmasında önceki
BF16 müdahalesinin düzelttiği 19 konumdan 5'i ve 13 konumdan 1'i bu kez
de düzeldi. E6 sırasıyla 127 ve 148 decode konumunda seçildi. Canlı yolda
E6'nın o anda seçilmediği konumlarda da geçmiş üzerinden değişim var:
sürekli W6'da 12 düzelen / 2 bozulan; W6→W4'te 5 / 1. Dolayısıyla canlı
net artışı önceki tek-token müdahalesinin doğrudan tekrarı olarak okumamak gerekir.

## Kaç bayt okundu?

Her iki yolda da E6-W4 kontrolünde, iki bloktaki tüm ölçülen doğrudan paket
okumaları toplam **822.804.480 B**. Aşağıda aynı pencere dizisi için fark var;
token veya E6 çağrısı başına bir ücret değil.

| E6-W6 koşulu | Sürekli V/O-W6: ek bayt | V/O W6→W4: ek bayt |
|---|---:|---:|
| W4 ile aynı GPU önbelleği (E6 için 144 MiB) | 13.730.447.360 B (12,79 GiB) | 15.739.781.120 B (14,66 GiB) |
| Yalnız E6'ya +72 MiB GPU önbelleği (216 MiB) | 47.841.280 B (45,625 MiB) | 47.841.280 B (45,625 MiB) |

E6 dışındaki **her paket kimliğinin okuma sayısı** iki kontrolde de
değişmedi. Her iki bütçede E6'nın üçüncü aşamasına ait aynı 288 farklı
paket kullanıldı. 144 MiB bütçede ikinci ve üçüncü aşamanın her biri sürekli
yolda 41.472, geçişli yolda 47.520 paket gönderimi gerektirdi (aşama başına
144 ve 165 tam okumaya eşdeğer); temel aşama iki yolda da 288 gönderim.
216 MiB ile üç aşamanın her biri yalnızca 288 gönderim. Bu bir disk bant
genişliği farkı değil, yeniden okumanın maliyeti. Daha büyük önbellek aynı
blok 1 logitlerini ve aynı rota dosyalarını verdi. Bütçe sabitken bunun
faydalı bir varsayılan politika olduğu gösterilmedi; ikinci bir metin paneli
ve eşit toplam VRAM'de alternatif yerleşim olmadan genelleme yapılmamalı.

## Ne karşılaştırılıyor?

Önceki [BF16 çıktı müdahalesi](MIXTRAL_E6_HOLDOUT.md), E6 seçildiğinde
orijinal BF16 girdide hesaplanmış bir FFN çıktısını kuantize yola veriyordu.
Bu deney o vektörü kullanmaz. Blok 0 attention ve RMSNorm'dan çıkan **gerçek
kuantize yol aktivasyonu** üzerinde E6'nın w1, w3 ve w2 matrislerine üçüncü
2-bit aşama eklenir. Çarpım/aktivasyon aritmetiği önceki paket koşusundaki
gibi FP32'dir; “kuantize girdi” bir aktivasyonu ayrıca 4 bite yuvarlamak değildir.
Blok 0 router'ı, karışım katsayıları ve diğer yedi uzman değiştirilmez.
Blok 1'de ölçülen, BF16 referansıyla aynı iki uzmanı seçmek (sıra önemsiz);
o bloktaki uzmanlar çalıştırılmaz. Model kalitesi veya görev doğruluğu değildir.

İki yolda da Q/K W4; V/O ya sürekli W6 ya da prefill W6, decode W4.
Eski mühürlü WikiText-2 paneli: 24 ayrı pencerede 6 prefill + 32 decode,
768 eşlenmiş ve öğretmen-zorlamalı decode konumu. Aktivasyonlar çıkarım
sırasında GPU'dadır; deneysel karşılaştırma için normalize girdinin bir
kopyası hash'lenir. İlk shard yalnız yerel embedding satırları için açılır;
paketli hesapta bir BF16 E6 ağırlığı veya BF16 ara çıktısı okunmaz.

- **Sabit geçmiş:** mevcut tokenın W6 E6 çıktısını ver, doğal E6-W4 blok 1
  K/V geçmişini kullan. E6 etkin değilse müdahale yok. Önceki tek-token
  BF16 deneyiyle doğrudan karşılaştırılabilen ölçü budur.
- **Canlı geçmiş:** E6 seçildikçe prefill dahil W6 çalışır; yeni K/V bir
  sonraki konuma taşınır. Her pencerede K/V sıfırlanır; ağırlık önbelleği
  24 pencere boyunca korunur. İki senaryo da aynı sabit tokenları tüketir.
- **I/O:** her yol için üç ayrı, boş HARP-Q önbelleğiyle başla: E6-W4
  kontrol, aynı bütçede E6-W6 ve yalnız E6'nın GPU önbelleği 576'dan 864
  slota çıkartılarak E6-W6. Slot başına 256 KiB, RAM ağırlık önbelleği
  sıfır. Canlı hesapta prefill ve decode dahil tüm hizalı paket okumalarını
  say. Sonradan yapılan sabit-geçmiş ve sayısal kontroller bu sayaca girmez.
  İzdeki her başarılı `io_uring`/`O_DIRECT` gönderimi gerçek dosya, konum
  ve uzunlukla indekslenir. Bu ölçü WSL/ext4 sanal blok aygıtına gönderilen
  paket baytlarıdır; Windows altındaki fiziksel SSD/NAND telemetrisi değildir.

## Yeniden üretim

WSL2, fiziksel GPU 0 (RTX 4090), sürücü 610.88, PyTorch 2.7.1+cu126,
Transformers 4.51.3, batch 1, deterministik eager attention, TF32 kapalı.
Hız ölçülmedi. Aşağıdaki komutlar önceki [WSL ortamını](MIXTRAL_TOKEN29.md)
ve aynı mühürlü paketleri gerektirir. Yeni shard veya paket oluşturulmaz.

Gerçek koşu: WSL `$r/e6-w6.vVtSo2/`; Mac'teki küçük kanıt kopyası
`build/e6-w6-vVtSo2/`. Kod: `b485072`. Sonuç SHA-256:
`598a73479edb6bb93d6cc5c4e8eb9222cc2217bf6e79fd8d4728ca8a25f3e414`;
paket izi: `81295f2f6958f395bd295cafc0921e3815259ca5a097fa248d66dd8e695dd87d`;
bağımsız denetim: `3813521d9ea7483ca786279efa392a940fd3e938bc9ecd01628dcb2d64d1a825`.
Mac ve WSL'de 618'er CPU testi geçti; Mac'te ayrıca 13 native test geçti,
20 platform testi açıkça atlandı. Mac'in kalite yeniden sayımı WSL özetiyle aynı.
Ek GPU sayısal kontrolünde ilk pencerenin ilk doğal E6 decode seçimi (konum 10,
rota [1,6]) kullanıldı. İki yolda aynı gerçek girdide paketli W4 ve W6 E6
çıktıları birbirinden farklıydı; **kendi hassasiyetindeki** bağımsız yoğun
dequantize-FFN ile en büyük bileşen farkı dört kontrolde en fazla
2,39 × 10⁻⁷ idi. Bu noktasal kontrol BF16 model kalitesi ölçümü değildir.

```sh
py="$r/model-venv/bin/python"
lib="$r/build/native/cuda/libharpq_torch_projection.so"
meta="$r/first-shard-rebuild.KTswJZ/meta"
first="$r/assets/model-00001-of-00019.safetensors"
prev="$r/e6-heldout.cn7F3D"
work=$(mktemp -d "$r/e6-w6-repro.XXXXXX")
args=(--lib "$lib" --meta "$meta" --first "$first" --base-package "$r/assets/package"
      --packs "$d/packs" --panel "$prev/panel")
"$py" scripts/run_mixtral_e6_residual.py "${args[@]}" --prior "$prev/run1" --out "$work/run1" \
  >"$work/run1.log" 2>"$work/run1.stderr"
"$py" scripts/audit_mixtral_e6_residual.py --run "$work/run1" --prior "$prev/run1" \
  --packs "$d/packs" --base-package "$r/assets/package" --trace "$work/run1.stderr"
"$py" scripts/check_mixtral_e6_residual_oracle.py "${args[@]}" --out "$work/oracle.json"
```
