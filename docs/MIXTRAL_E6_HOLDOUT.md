# Mixtral: blok 0 uzman 6 müdahalesi yeni tokenlarda genelleniyor mu?

## GPU sonuçlarına bakılmadan sabitlenen protokol

- Tek veri kaynağı: yerel WikiText-2 raw test ve önceki tokenizer. Test dizisini
  24 eşit konum aralığına ayır. Sabit NumPy PCG64 tohumu 620291 ile her aralıktan
  38 tokenlık bir pencere seç. Önceki 64 Mixtral penceresi, sonraki dokuz pencere
  (keşif tokenı dahil) ve yeni pencerelerle 64 token tampon veya 12-gram tekrarı
  varsa sıradaki adayı dene. Kararda model, router veya hata çıktısı kullanılmaz.
  Koordinatları ve token dosyasının SHA-256'sını GPU çalışmadan önce mühürle.
- Pencere başına 6 prefill + 32 teacher-forced decode. **24 × 32 = 768**
  decode konumunun tamamı iki politikada eşlenir. Hiçbir konum router sonucuna
  göre örnekleme alınmaz/çıkarılmaz. Sonuç görüldükten sonra örneklem büyütülmez.
- Orijinal BF16 blok 0→1 referansı. Paketli sürekli V/O-W6 ve prefill W6 →
  decode W4; Q/K ile uzman ağırlıkları W4. Her konumda doğal kuantize blok 0
  rotasını, katsayıları, diğer uzmanı ve attention residual'ını sabit tut. E6
  seçildiyse yalnız **ağırlıklandırılmamış E6 vektörünü**, BF16 blok 0'ın aynı
  konumdaki özgün normalize girdisi üzerinde çalışan BF16 E6 çıktısıyla değiştir.
  BF16 gate de E6'yı seçmişse doğal referans; seçmemişse bu ek oracle çağrısıdır.
  İkisini ayrı raporla. Kuantize gate E6'yı seçmemişse açıkça müdahalesiz say.
- Her müdahale tek konumluk: o politikanın doğal blok 1 geçmiş K/V'si aynı;
  geçerli tokenın attention ve router'ı yeniden hesaplanır. Müdahale edilmiş
  K/V sonraki tokenlara taşınmaz. Model ağırlıklarını BF16 saklama deneyi,
  serbest üretim, perplexity veya hız ölçümü değildir.
- Birincil: sıra önemsiz tam top-2 **kümesi** BF16 ile eşleşiyor mu?
  (i) düzeltilen / başlangıçtaki tüm hatalar, (ii) düzeltilen / E6 aktifken
  başlangıç hataları, (iii) bozulan / başlangıçta doğrular ve (iv) net doğruluk
  farkı = (düzelen − bozulan)/768. İkincil: sıralı tam top-2, iki router'da
  E6'nın birlikte seçildiği alt grup ve politika başına kapsama. Belirsizlik:
  24 pencereyi geri koyarak 10.000 kez yeniden örnekle (tohum 620292), net
  değişim ve onarım oranı için %95 yüzdelik aralık. İki politika arasında aynı
  pencere çekilişlerini kullan; aynı metnin tokenlarını bağımsız kabul etme.
