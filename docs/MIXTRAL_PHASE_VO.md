# Mixtral blok 0: prefill'de yüksek V/O, decode'da W4

Ön kayıt. Yeni shard yok. Önceki Mixtral pilotundaki altı WikiText test isteminden
ayrı koordinatlara sahip, daha önce Mistral için mühürlenmiş 64 × 65 ID'lik test
korpusundan satırlar 5,15,25,35,45,55 ve her satırda [16:30]. Satır 0 yalnız
ısınma. Her istek için altı prefill tokenı ve aynı GPU KV üstünde **sekiz**
ardışık tek-token decode: 36 prefill + 48 decode konumu. Doğal metnin kayıtlı
tokenları beslenir; serbest üretim veya tam-model perplexity ölçülmez.

Kararlar görülmeden sabitlenen beş kol: düz W4, sürekli V/O-W6 ve W8, yalnız
prefill'de V/O-W6 ve W8. Q/K ve tüm uzmanlar her zaman W4; gate ortaktır.
Her kolda özgün BF16 6+8 referansı yanında bağımsız **tek nedensel 14 konum**
yoğun oracle (V/O ağırlığı konuma göre seçilir), gerçek JIT ve O_DIRECT dosya
izleri kullanılır. Sıralı top-2 kesin, hidden/router/K/V tüm elemanları
atol=rtol=0,002. Her adımda önceki K/V CUDA üzerinde değişmeden kalmalı.
Ek kontrol: karışık kolda son V'nin ilk altı satırı sürekli yüksek kolun,
son sekiz satırı düz W4 kolunun aynı konumlarıyla bit-eşit; K her kolda aynı.

İzli kanıt ile izsiz süre örnekleri ayrı süreçlerde. İki uzman oturumu, sıfır
isteğe bağlı ağırlık cache'i; her işçide bir dışlanan ısınma. Üç tur sırası
(prefill/decode aşama sayısı): 22,33,32,44,42; tersi; 32,42,22,44,33.
Her karışık kol kendi sürekli yükseğine karşı bağımsız değerlendirilir:
prefill çıktıları bit-eşit, decode'da BF16'ya göre **en fazla 2 ek** küme
uyuşmazlığı / 48, **en az %2** daha az decode paket baytı ve **üç turun
her birinde en az %1** daha düşük medyan blok decode gecikmesi. Düz W4 ayrıca
raporlanır. Tüm koşullar gerekli. Sonradan eşik veya örnek değiştirilmez.
