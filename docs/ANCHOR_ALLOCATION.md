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
