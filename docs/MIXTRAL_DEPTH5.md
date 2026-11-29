# Mixtral: yeni metinlerde blok 2'den blok 4'e

## Ön kayıt — GPU sonuçları görülmeden

1. Kaynak önceki çalışmayla aynı resmi Mixtral-8x7B-v0.1 revizyonu
   `fc7ac94680e38d7348cfa806e51218e6273104b0`. Yalnız shard 3 yeni:
   4.983.004.016 bayt, SHA-256
   `09621567158d20692972a3458463550ea5a1ab2e327f4937aa27512e201fbdf1`.
   Shard 2/3 blok 3'ün 12/19 tensörünü, shard 3 blok 4'ün 31/31 tensörünü
   sağlar. Blok 5 eksik: çalıştırma. İlk üç paketi yeniden kullan.
2. WikiText-2 raw test'in yerel kopyası ve önceki tokenizer. Eski 64 pencereyi
   token token yeniden üret. Yeni başlangıçlar: 1000 (yalnız ısınma), 40000,
   80000, 120000, 160000, 200000, 240000, 280000, 320000. Her kesit 6 prefill +
   56 decode. Önceki 64 pencereye 64 token mesafe ve eski/yeni kesitler arasında
   12-gram tekrarı olmaması zorunlu. Dondurulan yeni kimlik dosyası:
   `ce5432904204c4369e31919b7dc99e14e55ee32dbf8a8d0a70d43427a1e8e3ef`.
3. Gerçek blok 0→1→2→3→4; aynı istek, aynı konum, her kol kendi aktivasyonunu
   sonraki katmana GPU'da taşır. W6 yalnız V/O içindir; Q/K ve uzmanlar W4.
   BF16 kaynak, sürekli W6 ve prefill W6 → decode W4. Her politika için ayrı
   tek geçişli nedensel yoğun oracle ve gerçek 6+1×56 paketli yürütme.
4. Birincil: aynı yeni girdilerde Δ₄−Δ₂. Δ, token başına BF16'ya göre göreli
   L2'nin karışık eksi sürekli W6 farkı. Sekiz istek üzerinden eşlenmiş 10.000
   bootstrap, tohum 20261129, iki taraflı %95 yüzdelik aralık. Üst uç <0 ise
   net azalış; alt uç >0 ise artış; aksi hâlde belirsiz. Δ₃−Δ₂ ve Δ₄−Δ₃'ü
   ayrıca bildir; net azalış tek başına monotonluk değildir. Eski panel ile
   yeni panel arasında metinleri eşleme. Bu son-logit veya dil kalitesi testi değil.
5. Tüm girdilerde birebir sıralı top-2, hidden/router/K/V için
   `atol=rtol=0.002`; aynı iki politikanın prefill'i bit düzeyinde eşleşmeli.
   Blok başına boş başlayan talep önbelleği: attention 256, seçildikçe açılan
   sekiz uzmanın her biri 576 adet 256 KiB GPU slotu; toplam en fazla 1216 MiB.
   RAM ağırlık önbelleği yok. Yeni blokta eski oturumlar kapanır. Beklenen
   ilk taleplerin dosya/ofset/uzunlukları gerçek okumalarla; tekrar talepleri
   GPU isabet sayaçlarıyla birebir eşleşmeli. Sıfır-cache koşusuyla hız/I/O
   kıyası yapma. Tam denetim ve aynı çıktıları kullanan çevrimdışı replay
   eşleşmeden kalite sonucu verme.
