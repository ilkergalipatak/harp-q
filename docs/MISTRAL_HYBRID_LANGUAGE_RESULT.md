# G33: yerel hata kazanımı Mistral'ın dil kaybına taşınmadı

4 Aralık 2026 · Tam Mistral-7B-v0.1 · WSL2 / RTX 4090 (GPU 0) · **Olumsuz sonuç.**
G32'de hibrit, sabit maskeye göre %8,51 daha az yerel gate/up ürün hatası verdi.
Buradaki ayrı testte, modelin gerçek sonraki tokena verdiği olasılık ölçüldü.
[Ön kayıt](MISTRAL_HYBRID_LANGUAGE_PROTOCOL.md) belge seçiminden önce mühürlendi.
Yeni veri indirilmedi, yeni ayar denenmedi.

| Ölçü (düşük daha iyi) | Sabit maske | Çiftler sabit, tekler dinamik | Hibrit − sabit |
|---|---:|---:|---:|
| Ortalama dil kaybı (nat/hedef) | 2,274595 | 2,287402 | +0,012807 |
| Perplexity | 9,723981 | 9,849315 | +%1,289 (göreli) |

Hibrit 16 belgenin yalnız **2'sinde** daha düşük kayıp verdi. Belge çiftleri
üzerinden 10.000 bootstrap örneğinin %95 aralığı ΔNLL için
**[+0,004989; +0,020797]**; ilk/son sekiz belgede fark **+0,015316 /
+0,010298**. Kötüleşme iki yarıda da aynı yönde. Bunlar tüm WikiText'in
perplexity değerleri değil; 16 ayrı 64-token başlangıçta, her belgede 63
nedensel sonraki-token hedefinin ölçümü. Panel, önceki HARP-Q deneylerinde
kullanılmamış belgelerden seçildi (62 aday, 16 kabul, sıfır çakışma).

## Ne karşılaştırıldı?

- İki kol ayrı süreçlerde 32 katman ve 224 projeksiyonun tamamını yürüttü.
  227 ortak ağırlık/norm tensörü aynı mühürlü GGUF'tan geldi. Gate/up için
  SSD'deki HARP-Q tabanları okundu; üst paket sadece seçildikten sonra
  istendi. Her kolun aktivasyonları kendi eski seçimlerinden geldi; hibrit
  BF16 öğretmenin veya sabit kolun ara çıktılarını kullanmadı.
- Her iki kolun 1.008 konumunun tamamında **84 çift + 133 tek** paket,
  **229.462.016 marjinal bayt/konum** doğrulandı. Çift maskeleri birebir
  aynıydı. Hibrit her konumda en az bir tek katman seçimini değiştirdi;
  toplam 5.640 paket başka bir paketle yer değiştirdi.
- Eşit mantıksal bütçeyi eşit SSD okuması diye yorumlamayın. Bu toplu
  hesapta bütün konumların ihtiyaçlarının birleşimi okunur: sabitte
  1.654.718.464, hibritte 1.738.276.864 bayt gate/up paket okuması
  (taban/orta/üst çağrıları 448/357/84 ve 448/432/84). Ortak GGUF
  trafiği dahil değil; bunlar tek-token decode hızı ölçümleri değil.
- WSL2, GPU 0 fiziksel UUID `GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`,
  Torch 2.7.1+cu126, CUDA 12.6, eager FP32, TF32 kapalı, batch 16 × 63,
  KV kaydı yok. İki kolda CUDA allocator tepe rezervasyonu 2.092.957.696 B.
  Yalnız kalite ölçüldü; zamanlama veya harici motora üstünlük iddiası yok.

## Kanıt ve karar

WSL arşiv kökü altındaki `protected-rate.ssFVOD/hybrid-nll.Mn0rpO`
dizininde [10 dosyalık kanıt listesi](evidence/mistral-hybrid-language.sha256)
ile `sha256sum -c` çalıştırılabilir. Kaynak listesi (ön kayıt dahil)
`0706764793261f5bee7d8e4e271c9ea5cb2ffc248df620f213c6846df7a48d89`;
karar `b42831a530556dc0611af3b25227955705406e78f03cf09f31dec02e751afdf8`.
İki GPU kolunda elle hesaplanan log-normalizasyon eksi hedef logiti ile
cross-entropy arasındaki en büyük fark < 2,5 × 10⁻¹⁵ nat. Mac'te iki
token-kayıp dizisinden bağımsız belge eşleştirmesi, bootstrap, bütçeler,
çift maskeleri ve tek katman takas sayısı yeniden doğrulandı.

**Karar:** Bu hibriti varsayılan seçim yapma; bu koşulda sabit maske daha
iyi. G32/G33 farklı paneller ve farklı ölçüler; sonuç yerel kazanımın dil
kalitesini garanti etmediğini gösteriyor, nedenini belirlemiyor. Sıradaki
ayırt edici deney: yalnız eski kalibrasyon belgelerinde eşit fiyatlı tek
paket takaslarının yerel SSE ve son token NLL üzerindeki etkilerinin
yönlerini eşleştir. G33'ü ayar veya yeniden seçim için kullanma.
