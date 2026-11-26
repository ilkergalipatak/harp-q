# Yerleşik Mistral W4: warp içinde tam 16 değerle deneme

[Önceki doğrudan çekirdek](RESIDENT_W4_WIDE.md) sıcak Mistral
matrislerinde hızlı statik W4 çarpımının yalnız %36–48'ine ulaştı.
Ters iki büyük şeklin dönüşümlü sonucunda da fark vardı. Nedenini henüz
bilmiyoruz. Bu deney zamanlanmış bölgede yapılan **ağırlık çözümünü**
değiştirir; SSD yolunu, ağırlık formatını, birikim sırasını ve
aktivasyon hassasiyetini değiştirmez.

Dört FP32 girdi/thread, 64 thread/satır ve 128 girdilik ölçek grubu
korunur. Bir warp her döngüde aynı satırın tek ölçek çiftini görür.
Warp içindeki lane 0…15, iki signed int2 kodun 16 mümkün birleşimini
özgün iki FP32 FMA sırasıyla üretir. Her lane kendi kodları için dört
kayıt seçimini shuffle ile yapar. Kalıcı tablo, ek ağırlık, global
belleğe yazma veya aktivasyonları Q8'e dönüştürme yoktur. Ek shuffle
maliyeti olası kazancı silebilir. Bu, ağırlıkların GPU'da zaten hazır
olduğu durum içindir; tam modelin GPU'ya yüklenmesini gerektirmez.

**Sonuçlar açılmadan:** aynı üç şekil, aynı sabit fixture hash'leri,
ggml b6000 Q4_0 ve Q4_1, batch=1, sıcak ve L2'yi aşan bankalar, altı
dengeli sıra, 128 warm-up/256 zamanlanan işlem. Eski deneyin saat, boyut,
tam sayısal karşılaştırma ve Nsight kuralları değişmez. CUDA regresyonu,
her satırı kesirli girdi ve farklı ölçeklerle genel çekirdeğe karşı bit
düzeyinde denetler. Yeni izde her HARP aralığında 256 `TableResidentW4Kernel`
çağrısı ve sıfır kopya şart. Araç bunların yerine eski çekirdeği kabul
etmemeli. Isınma dahil uçtan uca hızla çarpımın cihaz süresi ayrı kalır.

İlerleme eşiği: önceki tek geçen 14.336×4.096 dönüşümlü koşul korunmalı
**ve** önceki geçmeyen beş hücreden en az biri, yeni eşleşmiş ggml çarpımına
oranla **her** sırada ≥%85 ve altı saat kontrolüyle geçmeli.
Bu, yalnız adayı **ayrı, eşlenik doğrudan-vs-tablo ve eğitimli ağırlık
kontrolüne** taşır. Varsayılanı ya da gerçek servis yolunu açmaz. Daha
iyiye dönmeyen bir deneyde üretim ağacında yeni CUDA seçeneği bırakma;
kaynak commit'i, iz ve sonuç kaydı tekrara yeter.

```sh
# Ölçülen, dondurulmuş 219a72e checkout'unda:
bash scripts/run_resident_w4.sh "$GGML_STUDY" "$PY" "$NEW_STUDY" --lane-table
```

## Karar: reddedildi, çalışma zamanı kodundan çıkarıldı

RTX 4090/SM89, CUDA açık Release, ggml b6000. 33/33 native test atlanmadan,
518 Python testi ve altı dengeli sırada sayısal kontroller geçti.
İzler yeni çekirdeğin çağrıldığını doğruladı. Ancak altı koşulun **hiçbiri**
hız eşiğini geçmedi. Tabloda daha hızlı statik W4 çarpımının süresi /
HARP-Q çarpımının süresi, yüzde olarak medyan [min–maks]:

| Çıktı × girdi | Sıcak | Dönen bankalar |
|---|---:|---:|
| 4.096 × 4.096 | 46,25 [46,05–46,43] | 67,46 [63,92–73,33] |
| 14.336 × 4.096 | 39,38 [38,45–39,70] | 74,29 [71,75–75,42]* |
| 4.096 × 14.336 | 34,70 [34,15–35,84] | 52,07 [50,87–53,22]* |

\* Dönen iki dikdörtgende saatler sırasıyla 4/6 ve 5/6 eşleşti: resmi
sonuç **saatler nedeniyle belirsiz**, geçmiş ölçümle kesin bir yavaşlama
yüzdesi değil. Bu iki hücrede de gözlenen altı oran %85'in altında.
Önceki doğrudan çekirdeğin geçen hücresi korunmadı, yeni geçen hücre
yok. Üretime alınmadı; yeni tablo seçeneği açıkça reddedilir.
Bu süreler SSD yolunu veya üretilen tokenların gecikmesini ölçmez.
Ubuntu `harpq-w4-table.Te4OOy/study`, kaynak `219a72e`, bağımsız
okunabilir Nsight/sqlite özeti `audit.json` SHA-256
`be534ade0dd046418ab5dc10c96be993adacb5fb17262cc583ca1e52efe0433a`.
