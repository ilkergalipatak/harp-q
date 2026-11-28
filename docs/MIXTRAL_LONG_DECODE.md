# Mixtral ilk blok: 56 adımlık decode boyunca çıkış hatası

**Ön kayıt; RTX sonucu yok.** [Sekiz adımlık deneyde](MIXTRAL_PHASE_VO.md)
prefill W6 → decode W4 packet okumasını azalttı, ancak blok çıktısının BF16'ya
uzaklığı sürekli W6'dan büyüktü. Yeni soru: aynı tokenlarda bu **ek hata** geç
adımlarda ilk adımlara göre artıyor mu? Tek katmana öğretmen zorlamalı girdi
veriyoruz; dil kalitesi, üst katmanlarda hata birikimi veya serbest üretim testi değil.

- Aynı mühürlü WikiText test korpusu (SHA-256 protokolü önceki raporda).
  Eski pilotun isteklerinden ayrı satırlar: 3, 11, 19, 27, 36, 43, 51, 59.
  Satır 63 yalnız ısınma. Her satırın [0:62] kesiti: 6 prefill + 56 ardışık
  tek-token decode; her istekte yeni KV, istek içinde kesintisiz GPU KV.
  Ölçüm: 8 istek × 56 = **448 decode konumu**. Satır/örnek değişimi yapılmaz.
- Kaynak BF16, düz W4 (22), sürekli V/O-W6 (33), yalnız prefill V/O-W6 (32).
  Gate/norm sabit, Q/K/uzmanlar W4. Yeni shard, kalibrasyon veya kernel yok.
  Her aday için bağımsız tek nedensel yoğun kuantize referans ve gerçek paketli
  6+56 yürütme. Top-2 kesin, hidden/router/K/V elemanlarında atol=rtol=0,002.
  Her istek ve adımda paket kimliği ve aşaması, seçilen uzmanlar ve gerçek GPU
  KV geçmişi doğrulanmalı. Isınma da doğrulanır ama sonuçlara katılmaz.
- Çıkış hatası her decode tokenında ayrı hesaplanır:
  ‖hidden_aday − hidden_BF16‖₂ / ‖hidden_BF16‖₂ (FP64 analiz).
  Her istek için art arda 7 adet 8-token ortalaması; ağır normlu konumlara
  fazladan ağırlık verilmez. Birincil fark: karışık eksi sürekli W6 hata farkının
  son sekiz adım ortalaması eksi ilk sekiz adım ortalaması. Pozitif değer
  konumla birlikte farkın arttığını gösterir; sebebini tek başına kanıtlamaz.
- Üç **pilot eleme** sınırı: son dilimde karışık−W6 ≤0,05; bu farkın ilkten
  sona artışı ≤0,02; son dilimde karışık−W4 ≤0,01. Üçünün de sekiz istek
  üzerinden eşlenmiş %95 yüzdelik bootstrap aralığının *üst ucu* sınırın
  altında veya eşit olmalı (10.000 tekrar, seed 20261129). Sayılar göreli L2
  farkının mutlak birimidir. Veri görüldükten sonra ayarlanmaz. Sekiz bağımsız
  istek azdır; eşiği geçmek kalite eşdeğerliği, geçmemek nedensel zarar kanıtı
  değildir. Rota sayıları ve doğrudan okuma baytları yardımcı ölçütlerdir.
  İzli hata çalışmasından gecikme iddiası çıkarılmayacak.
