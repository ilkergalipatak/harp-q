# Son 2-bit paketi hangi çıktı satırlarına gelmeli?

**Önceden sabitlenen soru:** Mevcut Mistral-7B'de her FFN çıkışının
(`down_proj`, 4.096×14.336) ilk üç aşaması tam ise, dördüncü aşamayı eşit
fiyatlı 32 çıktı grubunun yalnız 16'sına getirelim. Bu bir W6/W8 karışımıdır;
hiçbir temel paket atlanmaz. Mixtral `w2` aynı şekildedir; deney eğitilmiş
Mixtral yönlendirmesi veya HARP-Q native SSD performansı değildir.

32 katmanın hepsi ve önceden mühürlü WikiText kaynakları: 32 eğitim ve 64
ayrı değerlendirme penceresi, her biri 64 girdi. İlk 8 konum W4, sonra
gate W4/up W6/down W8 referansı; yalnız son 56 konumda karar verilir.
Referans aktivasyonları her kolda aynıdır. Amaç W8 down çıktısına uzaklıktır,
özgün BF16'ye uzaklık veya perplexity değildir. Önceki dil deneylerinde
kullanılan bu pencereler yeni bir kör yayın testi değildir.

- Her token ve 128 çıktı satırı için gerçek düzeltme enerjisi
  `||y8-y6||²`. Tüm 32 grubun toplamına böl; seçilmeyenlerin payı kayıptır.
- Güçlü sabit kontrol: eğitimde ortalama gerçek enerji payı en yüksek 16
  grup. Aynı eğitim hedefine göre hiçbir başka sabit 16 grup daha iyi değildir.
- Aday: yalnız mevcut girişin kanal enerjisi `x[j]²` ve çevrimdışı tablo
  `sum_i (W8[i,j]-W6[i,j])²` ile puanla; i, o 128 satırdır. Tabloyu
  katman maksimumuna bölüp FP16 sakla. Eğitimde gerçek payın ortalaması
  ile öngörülen payın ortalaması arasındaki oranla her grubu ölçekle (FP32).
  Değerlendirme çıktıları seçiciye verilmez. Eşit puanda küçük satır grubu.
- Tanısal tavan: gerçek token düzeltmesini önceden görerek seçilen 16 grup;
  çalıştırılabilir bir yöntem değildir. Her karar için paket sayısı, mantıksal
  ve 4 KiB hizalı baytlar gerçek mühürlü indeksten eşit çıkmalıdır. Ön hesap
  ve ek tablo belleğini bedava sayma; çok tokenlı grubun okuma gereği
  seçilen satırların **birleşimidir**.

**Karar:** Her token ve katmana eşit ağırlık. Adayın sabit kontrole göre
eksik enerji payındaki ortalama mutlak düşüşü ≥0,01, 32 katmanın en az
24'ünde iyileşme ve 64 pencereyi ikişer komşu pencere olarak öbekleyen
10.000 tekrarlı eşlenik bootstrap'ın alt %95 sınırı >0 olursa **ayrı
uçtan uca kalite deneyine** geç. Sağlanmazsa bu kural için native
seçmeli okuma geliştirme. Fiziksel tasarruf veya hız iddiası için ayrıca
gerçek native okuma, kopya ve gecikme kanıtı gerekir.
