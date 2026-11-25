# Mistral-7B: yalnız bütçeye sığan katmanlarda W6

Deneysel `--spread-w6-layers` seçeneği, [mevcut tek-istek komutunda](ROW_EMBEDDING.md#kullanım)
`--prefix 2` yerine `--aligned-read-budget-bytes 4294967296 --eligible-prefixes 2 3`
ile birlikte kullanılır. Onarılmış Mistral, doğrulanmış paket tablosu, extent okumaları
ve giriş satırı indeksi gerekir. Seçenek verilmezse mevcut tekdüze politika değişmez.

Her geçişte önce yalnız istenen giriş satırlarının hizalı maliyetini ve 32 katmanın
W4 maliyetini ayır. Native maliyet o anda GPU ve RAM'deki **gerçek** temel paketleri
düşer. Bütçe W4'e yetmiyorsa hiçbir ağırlık okuması başlatma. Kalanla sığan her
tam katman için yedi projeksiyonun üçüncü aşamasını katman çalışırken getir.
Aşama maliyeti 224 girdili manifestten doğrulanır; yerel W6−W4 farkıyla eşleşmezse
reddet. Tam üçüncü aşama kullanılamıyorsa W4 ile sürdür. Eksik ikinci aşama bu
özel W4/W6 profilini reddettirir; bu, genel W2 temel çalıştırma yolunu değiştirmez.
Seçim, katman indeksinin beş bitini ters çeviren sabit sıraya göre yapılır;
aktivasyonlardan, gelecekteki tokenlardan veya kalite verisinden öğrenilmez.

Her `read_steps` girdisinde `w6_layers` katman indeksleri, `packet_quote` paket
tavanı, `layer_stage_bytes` tek katmanın yükseltme maliyeti ve `combined_charged`
gerçekte istenen paket + satır baytıdır. Karma geçişin tek bir hassasiyeti yoktur:
`prefix: null` olur; tamamı W4/W6 ise sırasıyla 2/3'tür. Okuma bütçesi model
açılışını, KV'yi ve GPU'da kalan çıkış başlığını kapsamaz.

**Ölçüm öncesi beklenti:** [önceki gerçek koşuların](JOINT_ROW_BUDGET.md)
20 geçiş kaydında her katmanın üçüncü aşaması 59.310.080 bayt. Aynı 4 GiB
geçiş tavanında soğuk cache ile 8 katman sığar. Doğrudan satırlar + 704 MiB
GPU paket cache'iyle sıcak geçişlerde 2 GiB host zarfında 23, 4 GiB zarfta 32
katman sığar. Bunlar eski okumalar üzerinde yeniden hesaplanmış kapasitelerdir;
yeni yolda ölçülmüş skor, gecikme veya dil kalitesi değildir.

**RTX doğrulama protokolü:** `PYTHON="$PY" bash scripts/embedding_row_pilot.sh "$INDEX" "$NEW_DIR" --spread`.
İki ayrı soğuk süreç, swap kapalı 2/4 GiB RAM, 2.560 MiB GPU tanığı,
batch 1, “The sky is” (BOS dahil 4 giriş), 4 yeni greedy token. Soğukta
8 katman; sonraki 3 geçişte sırasıyla 23 veya 32 katman. Her geçişte
başvurulan katmanların kimlikleri, girdi satırları, gerçek paket sayacı ve
birleşik okuma ayrı doğrulanır. Sonra sınırsız bir doğruluk sürecinde,
aynı 7 pozisyon tek seferde KV kullanmadan hesaplanır; her projeksiyon için
o pozisyonun beklenen hassasiyeti bağımsız olarak atanır. Her iki zarfta
7 × 32.000 sonlu skor için `allclose(atol=.002, rtol=.002)`, tüm argmax'lar
ve dört token aynı olmalı. Bir başarısızlıkta koşu atılmaz veya tekrarla
değiştirilmez. Bu kontrol süre, PPL veya hangi katmanın daha önemli olduğunu ölçmez.
