# G29 — Mistral'da ek paket fiyatını koruyan karma taşıma

Deney kararı, bu adayın GPU zamanları görülmeden kaydedildi. [G28](MISTRAL_DECODE_CODEC.md) aynı 217 seçimin tüm gövdeler literal saklandığında G11'in marjinal dosya bütçesini aştığını gösterdi. Tek değişiklik: seçime bağlı tek-katman orta paketini eski kodlanmış gövde ve eski hizalı fiyatıyla sakla; zorunlu taban ve çift-katman ortası G27'deki literal gövdeler olsun. Çift katmanın seçilen son gövdesi zaten literaldi. G11'in tarife, seçici, veri ve kabul koşulları değişmez.

1. Yalnız mevcut iki mühürlü bankayı kullan. Yeni indeks ve orta dosyası oluşturulabilir; taban ve son dosyayı yazma. Her orta çerçevenin önceki yeni taban bağı doğru olmalı. 224 olası tek-katman ortasının **tümünü** koddan açıp eski doğrulanmış kuantize bitlerle karşılaştır. Her birinin hizalı fiyatı 1.101.824 B, çift katmandaki her seçilebilir son aşamanınki 987.136 B olmalı.
2. İndeks dahil yeni gate/up bankası 1.894.719.488 B. Kodlanmış kontrol ve karma aday, her geçişte tam 229.462.016 B isteğe bağlı aşama satın almalı. İndeks/ortak/gerçek toplam ücretler ayrıca gösterilir. Eşit *toplam* dosya bütçesi iddiası yok.
3. WSL2'de yalnız RTX 4090 GPU 0, batch 1, aynı dört prompt tokenı ve üç geri besleme; dört yeni 4 GiB GPU / 4 GiB takassız host süreci: **LUT → karma → karma → LUT**. Eski zamanları yeni kontrol diye kullanma. G21’in orijinal bağımsız sayısal tanığı, yönlendirme maskeleri, H2D ve paket sırası her adımda eşleşmeli. Ofsetler kendi indeksine ve fiziksel okuma dizisine göre doğrulanmalı. Karma kolda yalnız 133 satın alınan kodlanmış ortanın 16'şar alt gövdesi/adım çözülmeli.
4. Her iki ters sıra çiftinde medyan decode ileri geçişi ≥%20 kısalmalı, sıcak dosya artışı ≤%6 ve indeks dahil banka artışı ≤%8 kalmalı (G27 ile aynı eşikler). Bu üçüne ek olarak marjinal ücretin eşitliği **her geçişte** şarttır. Geçmek, yalnızca bu HARP-Q iç karşılaştırması için teknik kabul; yeni belgelerde dil kalitesi, başka mimariler, harici motor veya ürün kararı değil.

## RTX 4090 sonucu: ek ücret sabitken hızlandı

**İki sıra çiftinde de eşik geçti.** WSL2/Linux 6.6.87.2, ext4, Ryzen Threadripper PRO 9955WX, RTX 4090 GPU 0 (24.564 MiB, SM 8.9), sürücü 610.88, Torch 2.7.1+cu126/CUDA 12.6. Mistral-7B-v0.1’in 32 bloğu, batch 1, deterministik eager, TF32 kapalı. Dört yeni takassız 4 GiB host scope'u, her birinde 4 GiB GPU ayırıcı sınırı. Ayrı ısınma isteği yok. Aynı dört prompt tokenı soğuk başlayan her süreçte sırayla işlendi; süre karşılaştırması yalnız sonraki üç gerçek geri beslemenin senkronize model ileri geçişleri.

| Sıra | Üç decode adımı (s) | Medyan (s) | Host zirvesi (GiB) |
|---|---|---:|---:|
| 1 · kodlanmış LUT | 43,808 / 43,747 / 43,760 | 43,760 | 2,411 |
| 2 · karma | 8,733 / 8,469 / 8,415 | 8,469 | 1,681 |
| 3 · karma | 8,567 / 8,583 / 8,489 | 8,567 | 1,648 |
| 4 · kodlanmış LUT | 43,971 / 43,756 / 44,232 | 43,971 | 1,653 |

Eşleştirilmiş medyan süre azalışı **%80,65 / %80,52** (5,17× / 5,13×). İki LUT ve iki karma isteğin her biri yedi ileri geçişte aynı dört yeni ID'yi (272, 3607, 354, 272) üretti. Yedi farklı karar maskesi, tüm katman girdi/ürün tanıkları, 224.000 logit ve 448 K/V tensör görüntüsü koşu başına G21'le bit eşit. Her istekte çözücü çağrısı kontrol/karma **90.160 / 14.896**, baştan sona gate/up H2D **11.583.029.248 B** ile eşit. Dört süreçte de GPU ayırıcı reserved zirvesi **2.015.363.072 B (1,877 GiB)**. Host zirvelerinin sıra farkından RAM üstünlüğü çıkarmıyoruz; başka bütçede koşulmadı.

**Bedel:** 28/28 geçişte her kolun gerçek ek çerçeve ücreti **229.462.016 B**. İndeks/ortak dahil toplam sıcak dosya ücreti 2.139.918.336 → 2.253.746.176 B (**+%5,3193**); indeks dahil banka alanı **+%6,3916**. Başlangıç dahil tam isteğin ağırlık okumaları 16.635.711.488 → 17.432.506.368 B. Fiziksel okuma talebindeki dosya baytlarıdır, cihazın NAND sayacı değil. Yalnız dört prompt ileri geçişinin toplamı LUT'ta 177,79 / 178,28 s, karmada 35,53 / 35,62 s; süreç/tokenizer başlatma dahil olmadığı için bu bir TTFT ölçümü değil.

Mac/WSL bağımsız özetleri bayt eşit: sonuç `aa3cc3bc15631e39dd98d6474d393c76c64cd5bd0b02bb255f1e3c6f098d6a81`, bütçe `6aec6914a329705ad1ede3a218e79144ce676f6889425f003c235b793f0a3163`. Makbuz kopyasında toplamı koruyup 4.096 B'yi zorunludan isteğe bağlıya kaydırma, ofset kaydırma, katman ürün özetini veya çözücü çağrısını değiştirme ayrı ayrı reddedildi. [34 dosyanın kanıt listesi](evidence/mistral-priced-wire.sha256): `protected-rate.ssFVOD/priced-wire.sShu1y` kökünden doğrulanır. Büyük banka Git'te değildir.

**Karar ve sınır:** G11'in marjinal tarifesiyle uyumlu **bir servis adayı** var. G27'nin tümü literal düzenindeki yaklaşık 4 s/adım ise **başka bir ücretle** elde edilmişti; iki farklı sonucu tek kazanç gibi toplama. Burada ~8,5 s/adım hâlâ etkileşimli ürün performansı değildir. Tek kısa istem ve iki sıra çiftiyle p95, bağımsız kalite, rakip motor üstünlüğü veya ikinci mimariye genelleme yok. Yeni belge kabul edilmeden dil kalitesi veya Marian/Granite yayın çalışması açılmayacak.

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

## Tam katalog ve trafik hesabı

WSL2/ext4'te gerçekten oluşturulan banka: indeks dahil **1.894.719.488 B** mantıksal, **1.894.731.776 B** tahsis edilmiş dosya alanı. Taban/son paketlerin G27'yle aynı inode, orta paket ve indeksin farklı inode olduğu kontrol edildi. İki bankayı yan yana tutmanın *ek* tahsisi, yalnız ağırlık dosyaları ve indeks için **497.364.992 B**; bu bir token okuması veya bağımsız kurulumun boyutu değil. Üretimde ve bağımsız indeks denetiminde 1.120 çerçevenin 896'sı G27'yle aynı tel kimliğini korudu; değişen 224'ün tamamı tek-katman orta çerçevesiydi. Bu 224 gövdenin her biri ayrı ayrı yeniden açıldı.

Her geçişteki isteğe bağlı dosya bedeli maske dağılımına bağlı değildir: aynı aile kotalarıyla `84 × 987.136 + 133 × 1.101.824 = 229.462.016 B`. İndeks (73.728 B), zorunlu gövdeler (1.426.718.720 B) ve sıcak ortak ağırlıklar (597.491.712 B) eklenince **2.253.746.176 B/sıcak adım** çıkar. Eski LUT yoluyla aradaki 113.827.840 B fark artık bütünüyle zorunlu gövdelerde. Gerçek istek için hangi paketlerin ve fiziksel aralıkların okunduğu ayrıca denetlenir.

**İkincil trafik analizi (hız eşiği değildir):** Aynı kararları başka bir yerleşimle uygulayan [aranabilir HARP-Q okuyucusuna](MISTRAL_PROTECTED_WIRE_LIMIT.md) karşı da bu bankanın dosya trafiği genelde daha düşük denemez. G25'te mühürlenmiş 1.024 eski fit maskesinde karma maliyet `1.024 × 2.253.746.176 = 2.307.836.084.224 B`; aranabilir toplam 2.197.716.844.544 B. Karma toplam **%5,0106 daha yüksek**, tek tek daha düşük olduğu maske **0/1.024**. İkinci sonuç için yalnız toplama bakılmadı: görülen 2–17 önceden birleştirilmemiş seçimde aranabilir faturanın *üst sınırı* bile 2.157.125.632 B. G24'ün aynı gerçek indekslerdeki tüm olası maske sınırlarında, karma yerleşimin herhangi bir dosya tasarrufu sağlaması için en az 107, %1'e ulaşması için en az 130 seçim önceden birleştirilmemiş gruptan gelmeli. Mümkün en yüksek tasarruf %2,922; %5'e ulaşılamaz. Bunlar analiz sırasında hesaplanan faturalar; 1.024 yeni gerçek SSD/GPU ölçümü, kör kalite, harici motor veya hız kanıtı değil.
