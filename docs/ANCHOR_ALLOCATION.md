# Tam Mistral: sabit W6 okuma bütçesinde W4/W6/W8 seçimi

**Model kayıpları görülmeden kayıt.** HQRA0001 paketleri ve 224 projeksiyon
değişmeyecek. Birincil politika tek; hem WikiText hem Shakespeare'e aynı.
Bu, aktivasyondan öğrenilen **sabit** yerleşimin ve gerekli önekleri
okumanın testi; token'a bağlı zamanlayıcı veya hız testi değildir.

1. WikiText-2 train'den 16×64 gerçek girdi konumu, PCG64 620301.
   Testte iki panel, 64×64 hedef: WikiText-2 test (620302), Tiny Shakespeare
   (char-rnn `6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e`, 620303).
   Aynı Mistral tokenizer, BOS ekleme yok, her tabakadan bir pencere.
   WikiText'te eski W4, üst önek, MLP, altı kör ve Mixtral ana/E6
   koordinatlarını ve 64 konum çevresini dışla. Seçimler arası ortak
   12-token dizisi olmasın. Bunlar iki metin kaynağıdır; öneğitimden
   ayrıklık veya genel dil yeteneği iddiası değil.
2. Yalnız kalibrasyonda, özgün modelin ileri geçişinde her projeksiyonun
   gerçek girdisi X. Her önek için maliyet
   `Σ||X(W−Wk)ᵀ||² / Σ||XWᵀ||²`; tüm kalibrasyon konumları ve çıktı
   kanalları birlikte. BF16 kaynak / FP32 hesap, TF32 kapalı; sonraki
   projeksiyona **özgün** çıktı gider. Hedef token etiketleri kullanılmaz.
3. W4/W6/W8'den matris başına tek seçim. Dosya maliyeti manifestteki
   doğrulanmış hizalı önek toplamı; üst sınır **5.475.663.872 B** (sabit
   W6). Tam sayılı çok-seçenekli knapsack ile 224 oranın toplamını en aza
   indir; eşit hatada düşük maliyet, eşit maliyette deterministik seçim.
   Her planda aynı 224 B derinlik tablosunu ayrıca say. Plan kalibrasyon
   sonunda yazılır ve SHA-256'sı test başlamadan kaydedilir.
4. İki panelde aynı dört yol: seçilmiş plan; sabit W6; W8 üst referansı;
   her projeksiyon türünün derinliklerini sabit +13 katman döndüren,
   **aynı dosya ve H2D maliyetli** yerleşim kontrolü. Önceden sabitlenmiş
   llama.cpp b6000 Q4_K_M dış kontrolü aynı token kimliklerinde puanla.
   Kalite için GPU 0; örnekler arası KV yok. Ölçülen baytlar dosyadan
   okunan extent ve paket payload; fiziksel NAND değil. Saat kıyaslama yok.
5. Her panelde aday−W6 ortalama NLL ≤−0,005 nat/hedef ve tek yönlü
   eşlenmiş %95 üst sınır <0 ise W6'ya göre anlamlı pratik ilerleme;
   aday−döndürülmüş üst sınır <0 ise yer seçimi de desteklenir. Dış
   kontrol için asıl sınır aday−Q4_K_M üst ≤ln(1,01). Her panel ayrı:
   komşu pencere çiftleri, 32 küme, 10.000 tekrar, PCG64 620300.
   Başarısızlıkta aynı panellerde ayar değiştirme. Sonraki sistem
   deneyi için dış kontrolün iki panelde de geçilmesi gerekir; geçse
   bile [sistem kapısı](CROSS_FAMILY_DECISION.md) ayrıca açıktır.

**Değerlendirme öncesi mühür:** Panel manifesti
`8c0223d1a2e2bd954fca0f45bac214352f32d6ddacd0a158652d626a4bb5e3d6`;
kalibrasyon/DP planı
`d12185634b6e1e5ab3d36d00f0fd9774e11640fd05287619d141934d4f99b079`.
11 W4, 145 W6, 68 W8 projeksiyon; 5.475.237.888 B seçildi (425.984 B
kullanılmadı). Rastlantısal arama veya test sonucu ile yeniden seçim yok.
Kontrolün GGUF'u önceki konvansiyonel kontrolle byte düzeyinde eşleşmeli;
yeni panellerden önce eski 64 pencere kaybının her birinde sapma ≤0,002 nat.

## Tam model sonucu: yerel hatada kazanç, dil kalitesinde kayıp

**Karar: bu yerleşimi benimseme.** Fiziksel RTX 4090 GPU 0'da iki yeni
panelde de üç önkayıt koşulunun hiçbiri sağlanmadı. Tabloda perplexity
(düşük daha iyi); aynı satırdaki tüm yollar aynı 64 pencere × 64 sonraki
token hedefini gördü. “Döndürülmüş”, seçilen derinlikleri farklı katmanlara
dağıtır; hem dosya okuması hem H2D baytları seçilenle aynıdır.

| Panel | llama.cpp Q4_K_M | Sabit W6 | Seçilen W4/W6/W8 | Döndürülmüş | Sabit W8 |
|---|---:|---:|---:|---:|---:|
| WikiText-2 test | 21,3422 | 22,1229 | 23,4076 | 22,2422 | 21,2089 |
| Tiny Shakespeare | 19,0461 | 19,4374 | 20,4159 | 19,5386 | 18,2741 |

Seçilen eksi kontrol ortalama NLL ve parantezde tek yönlü %95 üst sınır,
nat/hedef. Artı işareti seçilenin kaybının daha yüksek olduğunu gösterir:

| Panel | Sabit W6 | Döndürülmüş | Q4_K_M |
|---|---:|---:|---:|
| WikiText-2 | +0,05645 (+0,07198) | +0,05107 (+0,06736) | +0,09237 (+0,11431) |
| Shakespeare | +0,04911 (+0,06142) | +0,04392 (+0,05473) | +0,06945 (+0,08404) |

Bağımsız bütçe çözücüsü optimumu doğruladı: eğitim metninde 224 yerel
hata oranının toplamı sabit W6'da 0,260072 iken seçilende 0,199452
(%23,31 daha düşük). Buna karşılık yeni metinlerde perplexity sabit
W6'dan %5,81 ve %5,03 daha yüksek. Bu iki bulgu çelişmiyor: özgün
aktivasyonlarda **tek tek projeksiyonların** çıktı hatasını ölçtük;
ardışık kuantize katmanların **nihai token olasılığına** etkisini değil.
W4'e indirilen 11 matrisin altısı ilk iki blokta, ikisi son blokta.
Bu bir yerleşim gözlemi; hatanın bu katmanlardan geldiğinin kanıtı değil.

| Bir panel geçişi / 224 projeksiyon | Dosyadan hizalı okuma (B) | Sıkıştırılmış H2D (B) | Derinlik tablosu (B) |
|---|---:|---:|---:|
| Seçilen veya döndürülmüş | 5.475.237.888 | 5.342.494.720 | 224 |
| Sabit W6 | 5.475.663.872 | 5.343.543.296 | 224 |
| Sabit W8 | 7.264.534.528 | 7.088.373.760 | 224 |

W8'in Q4_K_M'ye karşı NLL üst sınırı WikiText'te +0,00260,
Shakespeare'de −0,03226: **ikisi de %1 perplexity toleransının içinde**.
Bu ikincil bir kalite kontrolüdür. W8, W6'dan %32,67 daha fazla paket
baytı okudu. Q4_K_M tamamen GPU'ya yüklü bir kalite referansı; bu sonuç
eşit VRAM, fiziksel NAND trafiği, üretim hızı veya gecikme üstünlüğü değil.
HARP tarafında aktivasyonlar GPU'da, yalnız istenen paket önekleri okunur,
aynı anda bir yoğun projeksiyon oluşturulur. Paylaşılan embedding/norm/başlık
iki HARP yerleşiminde de aynı; yukarıdaki baytlar KV ya da bunların maliyeti değil.

## Denetim ve yeniden üretim

- WSL2 Ubuntu 26.04, ext4 buffered I/O, fiziksel RTX 4090 GPU 0 (SM89),
  sürücü 610.88, PyTorch 2.7.1+cu126; deterministik, TF32 kapalı.
  HARP: bağımsız pencereler aynı batch'te, KV yok. GGUF: llama.cpp b6000
  (`4762ad7316dcdec20016ab5985fb46a27902204d`), her pencere için
  temiz bağlam, 33/33 katman GPU'da. Isınma veya zaman kıyası yok.
- İki özgün shard ve HQRA0001 paketleri yeniden kullanıldı. Dış kontrolü
  üretmek için kaynak tokenizer ve model kartı dahil özgün metadata,
  Transformers 4.51.3, SentencePiece 0.2.0, Protobuf 5.29.5, b6000
  F16 dönüştürücüsü ve `llama-quantize … Q4_K_M 8` kullanıldı.
  Eksik/farklı başlıkla üretilen dosyalar yeni panellerde kullanılmadı.
  Kanonik GGUF 4.368.439.488 B, SHA-256
  `5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32`.
  Eski 64 pencereyle en büyük NLL farkı 4,09×10⁻¹⁴ nat.
- WSL deney kökü `$r/anchor-allocate.LRK8uR`; küçük yerel kopyalar
  `build/anchor-allocate-LRK8uR`. Ham logitler WSL'de kaldı. Bağımsız
  CPU puanlayıcı altı ham logit dosyasında 12.288 hedefi yeniden eşledi;
  pencere kayıplarının azami farkı 1,07×10⁻¹⁴ nat. SHA-256:
  `raw-proof.json` = `0633b4f1e888e24a9daae12b01823d6560cae5b326539f5a6e790c74ca44003c`;
  bütçe ve karar denetimi `audit.json` =
  `0aee071718705331de7ecf9531aa708556a8510692b65a719d77124a03b7862f`,
  WSL ve Mac'te bayt bayt aynı. 645 taşınabilir test iki makinede de geçti.

Komut sırası (yollar deney girdilerini gösterir; yeni ölçüm için çıktı
yolları önceden var olmamalı; GPU görünürlüğü fiziksel GPU 0 UUID'siyle sınırlı):

```sh
export PYTHONPATH=src:scripts
python scripts/freeze_anchor_allocation.py "$train" "$test" "$play" "$tok" "$w4" "$upper" "$mlp" "$e6" "$replica" "$out/panels"
python scripts/run_anchor_allocation.py fit "$model" "$packs" "$lib" "$out/plan.json" "$out/panels/cal.npy"
# Fit kaydının gerçek SHA-256'sını testten ÖNCE kaydet (yukarıdaki kayıt değişmez).
python scripts/run_anchor_allocation.py score "$model" "$packs" "$lib" "$out/score" "$out/panels" "$out/plan.json" "$plan_sha"
python scripts/score_anchor_external.py "$gguf" "$score_control" "$out/panels" "$old_ids" "$archive" "$out/external"
python scripts/audit_anchor_allocation.py "$out" "$packs/manifest.json" "$archive"
python scripts/audit_anchor_gguf_raw.py "$out" "$old_ids"
```

**Sıradaki sınama:** bu iki paneli ayar için kapalı tut. Ayrı eğitim
metinlerinde, aynı W6 ileri geçişinde bir seferde tek katmanın paket
derinliğini değiştirip nihai token kaybını ölç. Yerel hata sıralamasıyla
karşılaştır; ortak kalibrasyon metninde bir aday seçilirse ayrı bir eğitim
doğrulamasından ve ardından *yeni* kör panellerden geçir. Kalite ve sistem
kapıları geçilmeden başka model ailesinde genellenebilirlik iddiası yok.
