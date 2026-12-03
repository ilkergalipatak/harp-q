# G29 — Mistral'da ek paket fiyatını koruyan karma taşıma

Deney kararı, bu adayın GPU zamanları görülmeden kaydedildi. [G28](MISTRAL_DECODE_CODEC.md) aynı 217 seçimin tüm gövdeler literal saklandığında G11'in marjinal dosya bütçesini aştığını gösterdi. Tek değişiklik: seçime bağlı tek-katman orta paketini eski kodlanmış gövde ve eski hizalı fiyatıyla sakla; zorunlu taban ve çift-katman ortası G27'deki literal gövdeler olsun. Çift katmanın seçilen son gövdesi zaten literaldi. G11'in tarife, seçici, veri ve kabul koşulları değişmez.

1. Yalnız mevcut iki mühürlü bankayı kullan. Yeni indeks ve orta dosyası oluşturulabilir; taban ve son dosyayı yazma. Her orta çerçevenin önceki yeni taban bağı doğru olmalı. 224 olası tek-katman ortasının **tümünü** koddan açıp eski doğrulanmış kuantize bitlerle karşılaştır. Her birinin hizalı fiyatı 1.101.824 B, çift katmandaki her seçilebilir son aşamanınki 987.136 B olmalı.
2. İndeks dahil yeni gate/up bankası 1.894.719.488 B. Kodlanmış kontrol ve karma aday, her geçişte tam 229.462.016 B isteğe bağlı aşama satın almalı. İndeks/ortak/gerçek toplam ücretler ayrıca gösterilir. Eşit *toplam* dosya bütçesi iddiası yok.
3. WSL2'de yalnız RTX 4090 GPU 0, batch 1, aynı dört prompt tokenı ve üç geri besleme; dört yeni 4 GiB GPU / 4 GiB takassız host süreci: **LUT → karma → karma → LUT**. Eski zamanları yeni kontrol diye kullanma. G21’in orijinal bağımsız sayısal tanığı, yönlendirme maskeleri, H2D ve paket sırası her adımda eşleşmeli. Ofsetler kendi indeksine ve fiziksel okuma dizisine göre doğrulanmalı. Karma kolda yalnız 133 satın alınan kodlanmış ortanın 16'şar alt gövdesi/adım çözülmeli.
4. Her iki ters sıra çiftinde medyan decode ileri geçişi ≥%20 kısalmalı, sıcak dosya artışı ≤%6 ve indeks dahil banka artışı ≤%8 kalmalı (G27 ile aynı eşikler). Bu üçüne ek olarak marjinal ücretin eşitliği **her geçişte** şarttır. Geçmek, yalnızca bu HARP-Q iç karşılaştırması için teknik kabul; yeni belgelerde dil kalitesi, başka mimariler, harici motor veya ürün kararı değil.

## Yeniden çalıştırma

[G27'nin fiziksel banka ve G21 ortamı](MISTRAL_DECODE_CODEC.md) gerekir. `G29` yeni ve özel bir dizin; içine `launch_priced_wire.sh`, `build_priced_wire.py`, `run_decode_codec.py`, `src/harpq/literal_transport.py` (adı `literal_transport.py`) kopyalanır. Eski G27'nin yardımcıları ve SHA listesi değişmeden kalır. Taban/son dosyalarının aynı aygıtta hard link ile paylaşılması gerekir; üzerine yazılmaz. Sonuçtan önceki adımlar:

```sh
bash "$G29/launch_priced_wire.sh" build "$G27" "$G23" "$G21" "$G19" "$FITDIR"
# Basılan builder.json SHA'sı; kaynak denetimini geçmeyen veya yarım bankayla ilerleme.
bash "$G29/launch_priced_wire.sh" run "$G27" "$G23" "$G21" "$G19" "$FITDIR" "$BUILDER_SHA256"
```

Sonradan denetim GPU/model gerektirmez. G27'nin `bank/variant/literal/split/index.bin` dosyasını boş `G29/source-literal-index.bin` konumuna kopyala; denetçi bu eski indeksi önceden bilinen SHA ile doğrular. G29'da yeni `builder.json`, `bank/variant/hybrid/{banks.json,split/index.bin}`, dört koşunun `{codec.json,split.json,split-trace.json,receipt.sha256}` kayıtları, G21'de iki split tanığı gerekli.

```sh
PYTHONPATH=src python scripts/audit_decode_codec.py "$G29" "$G21" "$BUILDER_SHA256"
PYTHONPATH=src python scripts/audit_decode_codec.py "$G29" "$G21" "$BUILDER_SHA256" --budget
```
