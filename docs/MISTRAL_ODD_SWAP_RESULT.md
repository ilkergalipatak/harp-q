# G34 · Hangi tek-paket takasları yerel hatayı azaltırken dili kötüleştirdi?

**4 Aralık 2026 — yalnız eski kalibrasyon; G33 belgeleri kullanılmadı.**
Tam Mistral-7B-v0.1'de 73 eşit fiyatlı katman-içi takasın **her birinde**
en az bir hedefte yerel hata azalırken gerçek sonraki tokenın negatif
log-olabilirliği (NLL) arttı. Buna karşılık **hiçbir takas** 1.008
hedefin ortalamasında yerel hatayı azaltmadı. İlki tek tek tokenlar,
ikincisi bütün kalibrasyon geçmişleri hakkında bir sonuçtur.

## Sayımlar ve paket kimlikleri

Her gözlem bir takas, bir geçmiş ve bir girdi konumudur. 73 × 16 × 63 =
**73.584** eşleştirilmiş gözlem; bunlar 73.584 bağımsız belge değildir.
ΔSSE < −10⁻⁸ yerel iyileşme; bunların içinde ΔNLL > 10⁻⁴ nat ters yön,
|ΔNLL| ≤ 10⁻⁴ nötr. Payda tüm konumlar değil, **yerel hatanın azaldığı**
konumlardır.

| Sıfır tabanlı katman | Yasal çift | Yerel hata azaldı | Bunlarda NLL arttı | Nötr | NLL azaldı |
|---|---:|---:|---:|---:|---:|
| 1 | 40 | 13.285 | 5.841 | 1.539 | 5.905 |
| 13 | 33 | 12.414 | 5.602 | 1.206 | 5.606 |
| **Toplam** | **73** | **25.699** | **11.443 (%44,53)** | **2.745 (%10,68)** | **11.511 (%44,79)** |

Ters yönün **mutlak sayısına** göre örnekler. A → B: A'nın üst paketini
çıkar, B'nin üst paketini al. Sayılar paket grubudur; bit sayısı veya
token numarası değildir.

| Katman | A → B | Yerel hata azaldı | Bunlarda NLL arttı | Bu alt kümede ortalama ΔNLL (nat) |
|---|---|---:|---:|---:|
| 13 | 12 → 4 | 473 | 220 | +0,000594 |
| 13 | 1 → 4 | 477 | 217 | +0,000536 |
| 13 | 12 → 2 | 449 | 213 | +0,000331 |
| 1 | 8 → 13 | 427 | 201 | −0,000034 |

İlk üç satır genel sıralamada ilk üçtür; son satır katman 1'de en sık
görülen örnektir. O satırda ters işaretin sık görülmesi, alt kümenin
ortalama NLL'sinin de artmasını gerektirmiyor. [73 çiftin eksiksiz
tablosu](evidence/mistral-odd-swaps.csv) her çift için genel ΔSSE/ΔNLL,
aynı hedefteki sayımlar, geçmiş sayıları ve koşullu ortalama içerir.
Çift başına genel ortalama ΔNLL: 52 çiftte artış, 15'inde azalma,
6'sında nötr. Herhangi birini bu sonuçla devreye alma.

## Ne ölçüldü, ne doğrulandı?

- [Ön kayıt](MISTRAL_ODD_SWAP_PROTOCOL.md) ve eski G03 fit maskesi.
  Katman 1'de 4 alınmış × 10 alınmamış grup, katman 13'te 3 × 11 grup.
  Diğer 14 tek katmanda sabit maske ya boş ya dolu; katman içinde yasal
  takas yok. 1.101.824 B'lık bir hak yine aynı fiyata verildi; toplam
  229.462.016 marjinal B/konum. Diğer katmanlar, tokenlar ve maskeler sabit.
- Eski öğretmen makbuzuna hash ile bağlı `block-fit-inputs.i64` dosyasının
  ilk 16 × 64 kimliği. Her dizide ilk 63 girdi bir sonraki 63 tokenı
  tahmin etti. Öğretmenin aktivasyonları değil sabit yolun güncel MLP
  girdileri kullanıldı. Yerel hata SiLU(gate) × up'ın **üst paket ucuna**
  göre kare hatasıdır; BF16'ya göre hata değildir. Dil kaybı, çıktıya
  kadar kalan tüm katmanlar yeniden hesaplanarak elde edildi.
- WSL2 / GPU 0 RTX 4090, sürücü 610.88, CUDA 12.6, Torch 2.7.1+cu126,
  eager FP32, TF32 kapalı. 32 katman, 224 projeksiyon, 227 ortak tensör.
  Tanı için gereken iki uç okundu (taban/orta/üst: 448/378/84). Bu bir
  üretim okuma veya hız ölçümü değildir.
- İlk başlatma eski Python modülü nedeniyle hesap öncesinde, ilk sayısal
  uygulama ise takassız tanık farkı 0,000188 nat ile **önceden konmuş
  0,00005** sınırını aştığı için reddedildi. Bu ikisinden sonuç alınmadı.
  Kabul edilen sürüm dikkat toplamını standart sırada tutar; her sorgu
  değişmemiş geçmiş ve yalnız kendi değiştirilmiş anahtar/değerini görür.
  Takassız yolun **1.008/1.008 NLL değeri birebir aynı**. İki ayrı tam
  nedensel ileri geçişte tanık ΔNLL en büyük farkı 0,00000321 ve
  0,00000345 natın altında. Küçük sentetik testte de yedi ayrı tek-konum
  müdahalesi ve bit düzeyinde takassız kontrol geçti.
- Kabul edilen WSL dizini: `protected-rate.ssFVOD/odd-single.81fw5Z/ordered`.
  [Sekiz dosyanın SHA-256 listesi](evidence/mistral-odd-swaps.sha256).
  Ham kayıp ve SSE dizilerinden 73 CSV satırı ayrıca Mac'te, token bazında
  yeniden sayıldı; ağırlıklar, tokenlar ve büyük diziler Git'te değil.

**Karar:** Yerel iyileşme bu kalibrasyonda dil kalitesinin yönünü tek
başına belirlemiyor. Bu, G33'ün hangi gözlemlerinin kayba yol açtığının
geriye dönük tespiti değil; veri ve müdahaleler farklı. Sabit kontrolü
koru. Sonraki araştırma sorusu: yalnız eski kalibrasyonda, paket
değişiminin MLP çıkış projeksiyonundan sonraki yönü ve büyüklüğü,
sonraki-token kaybının işaretini ham yerel SSE'den iyi ayırıyor mu?
