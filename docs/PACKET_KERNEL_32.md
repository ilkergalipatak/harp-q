# RTX 4090: Mistral-7B paket çekirdeğinin uzun üretim sınaması

Ön kayıt: [dört tokenlık deneyde](PACKET_KERNEL.md) değişen tek şey GPU'nun
paketi işleyen çekirdeğiydi. Bu sınamada aynı iki derlenmiş kütüphaneyi,
aynı onarılmış Mistral-7B ağırlıklarını ve [önceden seçilmiş iki
istemi](ROW_CLOCK.md) kullanıyoruz. Eski yerleşik çıkış katmanının
süreleri kontrol olarak kullanılamaz.

Her istem × 2 veya 4 GiB host sınırı × iki ters sıra × iki çekirdek =
16 ayrı soğuk süreç. Batch 1, bağlam tavanı 128, prefill sekizer token,
greedy, ilk EOS veya en fazla 32 yeni token. GPU paket cache'i 1152 MiB;
RAM paket cache'i 256 / 1280 MiB; swap kapalı, denetlenmiş CUDA MPS sınırı
2560 MiB. Her forward için **girdi satırları + ağırlık paketleri + 250 MiB
çıkış katmanı** birleşik hizalı okuma tavanı 4 GiB. Katman bazlı W4/W6.
Aktif KV GPU'da. Yeni ağırlık indirme ve Nsight profillemesi yok.

Gözlemci Python işçisini başlatmadan önce saati başlatır; yayımlanan her
tokenı dış süreçte zamanlar. Python açılışı ve prefill ilk tokendadır;
skorlar son token yayımlandıktan sonra CPU'ya kopyalanır. Her istem ve
bütçede dört koşunun bütün FP32 skorları, tokenları, model girdileri,
katman seçimleri ve uygulama aktarım sayaçları birebir aynı olmalıdır.
Her forward için üç kaynağın fiziksel okuma muhasebesi ayrıca denetlenir.
Eksik, hatalı veya farklı işi yapan koşulardan sonuç çıkarılmaz.

Her bütçe ve metrik için (ilk token, son token, ilk tokendan sonraki
aralıkların medyanı) dört eşli karşılaştırmanın **her birinde en az %5**
azalma gerekiyor. Tek tokenlık EOS olursa aralık ölçüsü o bütçede geçmez.
Tüm eşli değerler, olumsuz sonuçlar ve gerçek uzunluklar korunur. Bu test
genel kalite, ggml hızı veya farklı kartlara taşınabilirlik testi değildir.

Ubuntu'da yeni bir çıkış diziniyle, mevcut özel model kopyaları üzerinden:

```sh
PYTHONPATH=src:scripts "$PY" scripts/row_clock_run.py panel "$ROW_INDEX" "$NEW_PANEL" \
    --packet "$MATCHED_PACKET_STUDY" "$SEALED_HEAD"
```

Kaynak kimliği, kütüphane parmak izleri, süreç kanıtları ve token saatleri
kaydedilir; başarısız koşunun üstüne yazılmaz.

Ölçüm kaynağı `b15f5e7`. Ayrı CPU denetimi ilk EOS, bütün 32 bin logit,
katman kararları, girişte tekrarlanan token satırları, hizalanmış dosya-sonu
okumaları ve gerçek çıkış parçası sayısı dahil her geçişi yeniden denetler.
Fiziksel süreç blok okumalarının eşitliği bir kabul şartı değildir: işletim
sisteminin kütüphane okumaları da bu sayaca dahildir. Bunlar ayrı raporlanır.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 "$PY" scripts/audit_packet_clock.py "$NEW_PANEL" "$NEW_REPORT"
```

**Bağımsız sayısal kontrol (zamanlamanın dışında):** Her istem ve bütçenin
ortak yolunu bir kez daha çözer. Yerleşik giriş/çıkış, tek tek yoğun FP32'ye
açılan kuantize matrisler, KV kullanmadan tek nedensel geçiş. Her katmanda
geçmiş konumların W4/W6 hassasiyetleri korunur. İstem konumları dahil her
logit için `atol=rtol=0.002`, her konumda aynı argmax, tüm greedy ID'ler
ve 224 projeksiyon sırası şarttır. Bu, orijinal BF16 modele karşı bir dil
kalitesi testi değildir. Deney ve ilk denetim bitmeden GPU'yu çalıştırma.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 "$PY" scripts/replay_packet_clock.py \
    "$NEW_PANEL" "$NEW_REPORT" "$MATCHED_PACKET_STUDY" "$NEW_DENSE_DIR"
```

### Özgün checkpoint ile dil davranışı (ayrı tanı)

Yukarıdaki hız eşiği değişmez. Eşli panel ve kuantize yoğun tekrar
doğrulandıktan sonra, mevcut iki resmî Mistral shard'ının SHA'ları kontrol
edilir. Kaynak ağırlıklar matris matris FP32'ye açılır; 224 projeksiyonun
tamamıyla KV'siz nedensel hesap yapılır. Bu işlem zamanlanmaz. Yeni model
veya veri kümesi indirilmez.

1. **Aynı etiketlerde:** iki istemin kendi tokenları kullanılır. BOS hedef
   değildir; son istem konumundan tahmin edilen ilk üretilmiş token da bu
   hesaba girmez. İstem ve bellek sınırı bazında özgün ve HARP-Q ortalama
   negatif log-olasılığı (nat/token) ayrı raporlanır.
2. **Üretilen metinde:** her HARP-Q cevabının gerçek geçmişinde özgün
   modelin top-1 seçimi ve KL(özgün‖HARP-Q) hesaplanır. İki bellek sınırı
   farklı metne yönelirse eşli karşılaştırma ilk farklı karar **dahil** o
   noktada biter; sonraki geçmişlerin ölçüleri yalnız kendi cevabına aittir.
   Özgün modelin ortak konumlardaki skorları ayrıca karşılaştırılır.

Ters sıra tekrarları yeni dil örneği sayılmaz. İki istem; genel dil
kalitesini, kör korpus perplexity'sini veya rakiplere Pareto üstünlüğünü
kanıtlamaz. Bu, aynı kuantize ağırlıklara karşı kernel doğrulamasından ayrıdır.

**İlk sıra: yerleşim gözlemi, hız sonucu değil.** Ubuntu
`harpq-sustained-packet.ebxxF5/panel/case-00` … `case-07` kayıtlarında,
iki istem × iki bellek sınırındaki dört çiftin tamamında iki çekirdeğin
32 çıktı ID'si, bütün skor dosyasının SHA'sı, gerçek girişleri ve okuma
kararları aynı. Sıcak decode sırasında dar zarfta 23/32 katman W6
(kalan dokuz W4), geniş zarfta 32/32 katman W6. İki bellek sınırının
cevapları köprü isteminde ikinci, veritabanı isteminde altıncı çıktı
ID'sinde ayrılıyor. Bu nedenle farklı geçmişleri aynı kalite örneği gibi
eşlemiyoruz. Bu sekiz koşuda üç kaynağa toplam yüklenen hizalı okuma
geçiş başına 4.058.009.600–4.275.855.360 B (3,78–3,98 GiB).
Bu, NAND donanım sayacı veya token başına sabit maliyet değildir; çok
tokenlı prefill de dahildir. Dense modelin tüm katmanları her geçişte
hesaplanır; JIT yerleşimin kanıtı, küçük bir SSD trafiği garantisi değil.
Ters sıra, tüm izlerin bağımsız denetimi ve kalite hakemi bu gözlemden ayrıdır.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 "$PY" \
  scripts/score_packet_language.py score "$STUDY" "$NEW_OUTPUT" "$NEW_REPORT" \
  --pilot "$ORIGINAL_PILOT" --matched "$MATCHED_PACKET_STUDY"
```
