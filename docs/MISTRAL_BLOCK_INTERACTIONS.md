# Mistral-7B: sekiz W6 bloğunu uçtan uca kayıpla seçmek

**Ölçüm öncesi protokol, 25 Kasım 2026.** Önceki 8-blok başarısızlığından
doğan araştırma; yeni ağırlık, indirme, runtime varsayılanı veya hız iddiası yok.
Soru: aynı doğrudan okuma maliyetinde, W4 modelin hangi iki dörtlü blok
grubuna üçüncü residual aşaması verilirse sonraki-token kaybı azalır?

1. Sabit Mistral tokenizer ve WikiText-2 raw revizyonu önceki deneyle aynı.
   129 ID'lik pencereler, BOS/EOS eklemeden. Seçim: train'de sekiz merkez
   `floor(N*(8i+1)/64)`; kabul: train'de 16 ayrı merkez
   `floor(N*(4i+3)/64)`. Yeni doğrulama: test'te 32 merkez
   `floor(N*(4i+1)/128)`. Başlangıç merkez eksi 64. Eski Mistral deneyindeki
   aynı-split aralıklarıyla kesişim ya da seçilen ID dizilerinde birebir tekrar
   varsa dur. Konumlar farklıdır, corpus ve model bağımsız değildir.
2. 32 ardışık bloğu sekiz sabit dörtlüye ayır. Seçim pencerelerinde tüm W4,
   sekiz tek dörtlü ve 28 olası dörtlü çiftini tam modelde puanla
   (1.024 hedef/kol). Esas aday: en düşük ortalama NLL'li çift; eşitlikte
   küçük grup indeksleri. Toplamsal tahmin: tek başına en düşük NLL'li iki
   farklı grup. Etkileşim: L(AB) − L(A) − L(B) + L(W4), birim nat/hedef.
   Bu belirli gruplar ve girişler için sonlu fark; tek katman nedenselliği değil.
3. Aday dondurulduktan sonra kabul pencerelerinde (2.048 hedef) seçilen çifti,
   toplamsal seçimi, önceki yerel skorlu 8 bloğu, her dört blokta biri
   kontrolünü, W4'ü ve W6'yı karşılaştır. Başarı için seçilen çift **hem W4
   hem düzenli kontrole karşı en az 0,05 nat/hedef** kazanmalı, yerel seçimden
   iyi olmalı ve düzenli kontrolden pencerelerin en az üçte ikisinde daha iyi
   olmalı. Toplamsal seçimle aynıysa çift etkileşimini ölçmenin ek üstünlüğü
   sayılamaz. Tüm sonuçları sakla.
4. Kabul başarısızsa bu aday için doğrulama metninde kayıp hesaplama. Geçerse
   aynı koşulları ve **özgün checkpoint'i** yeni test pencerelerinde değerlendir
   (4.096 hedef); aynı eşikleri uygula. Aynı corpus üzerinde ikinci araştırma,
   yayıma yeterli bir bağımsız tekrar değil. Her aşamada FP32 logits ve kimlikleri
   koru; kaybı NumPy FP64 ve CUDA CE ile her hedefte karşılaştır. Kalite
   ölçümü dense, bir projeksiyon matrisi GPU'da; JIT trafiği bu yoldan türetilmez.

Yalnız iki kapı da geçerse sabit adayla native bağlantı: yeni doğrulama
pencerelerinin ilkinde ve sonuncusunda ilk dört logit vektörü, batch=1,
GPU KV (her pencerede sıfırlanır), aynı 256/256 MiB selektif base oturumu.
Sekiz argmax ve 256.000 logit `atol=rtol=0.002` içinde eşleşmeli.
Sekiz W6 bloklu gerçek yol soğuk adımda tam 4.270.325.760, sıcak adımda
3.767.009.280 B hizalı ağırlık okuması yapmalı. Bu bir hız deneyi değildir.

Ek **keşifsel** tanı: ilk dörtlünün eğitim NLL'si görüldükten sonra, eski
başarısız profili doğrudan sınamak için yalnız sekiz seçim penceresinde
2×2 müdahale tanımlandı: W4, yalnız 0–1, yalnız 26–31 ve ikisi birlikte.
Hangi bileşenin kaybı artırdığını ve toplamın basit toplama ne kadar uyduğunu
ölçer. Bu dört kol, 28 çiftin sırasını, kabul eşiğini veya doğrulama
seçimini değiştiremez; bağımsız doğrulama ya da eşit-maliyet yarışması değildir.
