# Mistral-7B: ortak, geçiş başına SSD okuma sınırı

Ölçüm öncesi protokol: daha önce doğrulanan, onarılmış Mistral-7B paketi
ve aynı FP32 giriş tablosu/satır indeksi kullanılacak. Yeni model indirilmez.
Amaç, çalışma anında istenen embedding satırlarının **hizalı istek boyunu**
da projeksiyon paketleriyle aynı bütçeye almaktır. Bu bir SSD aygıtı iç
trafiği, KV, model açılışı, süre veya kalite garantisi değildir.

1. Ubuntu/ext4 üzerinde ilk, son iki ve tekrar eden bir satır oku. Kaynak
   dosyaya iki O_DIRECT okuması yapılmalı, sıralı çıktı tamponlu okuyucuya
   eşit olmalı; son sayfa EOF'ta kısa dönse bile bütçeye tam istek yazılmalı.
2. Genel üretim komutu, soğuk paket cache'i, 704/256 MiB GPU/RAM,
   “The sky is”, tek greedy çıktı. W2/W4 seçilebilirken W4'ün soğuk
   projeksiyon maliyeti 3.795.845.120 B; dört ayrı giriş satırı 81.920 B.
   Tam 3.795.927.040 B ile W4, bir bayt eksiğiyle W2 seçilmeli. İki token
   da aynı prompt'un daha önce doğrulanan sabit-prefix ilk tokenına eşit
   olmalı. Yalnız W4'e izin verilirse eksik bütçe tek token yayımlamadan
   ve giriş ağırlığına hiçbir okuma göndermeden reddedilmeli.
3. İki ayrı no-swap host zarfı (2 ve 4 GiB), özel 2.560 MiB MPS sınırı,
   her koşulda ayrı soğuk süreç. Aynı doğrulanmış WikiText satırı 31:
   8+8 prompt, dört greedy çıktı, KV GPU'da. Her zarfta yerleşik giriş
   tablosu/256 MiB GPU paket cache'i ile doğrudan satır/704 MiB GPU cache'i
   karşılaştırılır; RAM cache'i sırasıyla 256 veya 1.280 MiB. İzin verilen
   W4/W6; forward başına 4 GiB birleşik okuma. Her iki yerleşimin **aynı
   prefix dizisini**, aynı dört tokenı ve birebir aynı 19×32.000 FP32 skoru
   vermesi aranır. Sıcak okumalar ve transfer ayrı raporlanır. W4'te önceki
   bağımsız yoğun skorlarla da karşılaştırılır. Tek sıra ve tek tekrar;
   iki bellekte genel kalite–gecikme üstünlüğü testi değildir.

## Ubuntu sonucu ve tekrar

Ubuntu 24.04, RTX 4090 / SM89, sürücü 580.178.04, CUDA 12.0, G++12,
980 PRO / ext4. Tek istek, batch 1, ısınma yok. Doğrudan satır okuyucu
var olan safetensors dosyasını açtı; ikinci model kopyası yok. Linux
izinde başlangıç ofsetleri 0 ve 524.255.232 olan iki doğrudan okuma var.
Toplam 57.344 B istendi; EOF nedeniyle 53.352 B döndü. Son iki satırın
ortak sayfası bir kez istendi. Tekrar eden son satır dahil dört çıktı
tamponlu bağımsız okuyucuyla byte-byte aynıydı.

Komut sınırı, iki önceden doğrulanmış sabit-prefix kontrolüyle eşleşti:
3.795.927.040 B → W4 → ID 272; bir bayt eksiği → W2 → ID 14579
(1.898.004.480 B harcandı). Yalnız W4 ve bir bayt eksikle seçim
başarısız: stdout boş, kaynak izinde yalnız O_DIRECT açılışı var. Dört
16 KiB faydalı satır için 81.920 B hizalı disk isteği, 65.536 B H2D.

| Host RAM sınırı | Beş geçişte hassasiyet | Yerleşik giriş: tek token geçişi | Satır + büyük paket cache'i: tek token geçişi | Azalma |
|---|---|---:|---:|---:|
| 2 GiB | W4 × 5 | 3.254.968.320 B | 2.906.337.280 B | %10,71 |
| 4 GiB | W4, ardından W6 × 4 | 4.048.015.360 B | 3.795.865.600 B | %6,23 |

Tablo, üç tek-token **decode** geçişinin her biri içindir (girdi satırı +
projeksiyonlar). Soğuk ilk geçişte yerleşik kol 3.795.845.120 B, satır
kolu ise buna ek 163.840 B istedi: cache boşken kazanım yok. Önceden
yerleşik kolun 500 MiB giriş tablosunu yüklediği açılış bu sınıra dahil
değil. Sonraki tek-token geçişlerinde ek satır H2D'si 16.384 B;
projeksiyon H2D'si her iki zarfta da geçiş başına 338.725.888 B azaldı.
Torch tahsis zirvesi 1.093.732.864 → 569.444.864 B; native GPU paket
rezervasyonu ayrıca 256 → 704 MiB. Dört süreçte de swap/OOM/fallback
yok, GPU'daki son aktif KV 4.980.736 B. Çıkışlar
`[4713,23843,28723,13]`; her zarfın iki yerleşiminde 19×32.000 skor
birebir aynı. W4 ve karışık W4/W6 skorları birbirine eşit değil.
W4 bağımsız yoğun referansında maksimum mutlak fark 0,00005675.
4 GiB için ayrı ve bellek sınırı olmayan referans sürecinde NumPy ile
açılan ağırlıklar, yoğun GPU projeksiyonu ve KV'siz tam nedensel
attention kullanıldı. İlk 8 konum W4, kalan 11 W6. Maksimum mutlak fark
0,00006676; 19/19 argmax ve dört greedy çıktı eşit. Referans da
kuantizedir: bu, orijinal FP modele karşı kalite ölçümü değildir.

Çalışma dizini: Ubuntu `/home/ilkergalipatak/harpq-joint-rows.rnx0Ba`.
Komut kaynağı `db6a96c`, ön protokol `0e88c71`, zarf işçileri `2fb7b32`.
`panel/audit.json`: `ad29b1236b4da1b0c483c495db6d3d4987d1ea4a7330be5989a53799cf0cfc7d`.
`cli-proof.json`: `3fadbb395d176ae80f4434ae97d20375f9e06a0460d3076a4d8c03430ed657a8`.
Yoğun karışık referans kaynağı `2f777a8`; `panel/gold4.npy`:
`e520628fa11ac08b88696b3f6cf9190175e1f32655d628d1604c3a2ae89bcfeb`.
Son komut denetimi `a54fc21`: Ubuntu ve Mac'te 460 Python testi, smoke
ve iki golden doğrulaması geçti. Mac native: 13 geçti; CUDA/Linux'a özgü
20 test açıkça atlandı. Sistem CMake kurulumu gerekmiyor.
Ubuntu'da pilotun kullandığı mevcut native derlemede CUDA ve io_uring
açık, SM89/G++12: 33/33 CTest geçti, atlanan yok (`ctest4090.log`).
Dışarıdan sabitlenmiş kaynak/indeks SHA'ları ve örnek komut için
[ilk deney](ROW_EMBEDDING.md#kullanım). Aynı komutta `--prefix 2` yerine
`--aligned-read-budget-bytes 3795927040 --eligible-prefixes 1 2`
kullanılır. Cohort ve geçmişten taslak doğrulama ile birleşik satır
bütçesi henüz desteklenmez. Açık dosya veya platform hatasında tamponlu
okumaya sessiz geçiş yoktur. Bu çalışma çıkış başlığını diskten akıtmaz.

```sh
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
bash scripts/embedding_row_pilot.sh "$INDEX" "$NEW_PANEL" --joint
CUBLAS_WORKSPACE_CONFIG=:4096:8 "$PYTHON" scripts/replay_joint_rows.py "$NEW_PANEL"
"$PYTHON" scripts/check_joint_cli.py "$STUDY" "$FIXED_STUDY" "$NEW_CLI_PROOF"
```

**Bir sonraki karar:** Aynı 2/4 GiB zarflarında satır yolunu ve yerleşik
kontrolü daha uzun, önceden sabitlenmiş prompt'larla ve dengelenmiş
çalıştırma sırasıyla karşılaştır. Model açılışı dahil ilk token, sonraki
token aralıkları, ilk EOS/32 token bitişi ve toplam okuma ayrı ölçülsün.
Hassasiyet dizisi ve eşlenmiş skorlar da saklansın: aynı çıktıda daha
az bayt ölçmek tek başına daha hızlı veya daha iyi model demek değil.
