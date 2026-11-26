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
bash scripts/run_resident_w4.sh "$GGML_STUDY" "$PY" "$NEW_STUDY" --lane-table
```
