# Mixtral: sabit toplam uzman belleğinde hangi ağırlıklar yerinde kalmalı?

## Sayımdan önce sabitlenen karşılaştırma

[Doğrulanmış XSum ve WMT16 üretim izleri](MIXTRAL_DECODE_ROUTES.md) aynen
kullanılır: iki görevin tüm satırları, 32 katman, yalnız ilk EOS öncesi en
çok 16 decode konumu. Bu ayrıca toplanmış kör veri değildir; önceki çalışmada
iki-koltuk açılış toplamları görüldü. Yeni sonuç karşı görevde yerleşimdir.

- Modelin tamamı için 16 ve 32 adet eşit büyüklükte **uzman tutma yeri**.
  Önceki native ayarlarda yer başına ayrılan 256 MiB üzerinden 4/8 GiB
  ağırlık rezervine karşılık gelir. Geçici aktarım/çalışma alanı, attention,
  KV ve ortak ağırlıklar dahil değil. Gerçek süreç VRAM tavanı değildir.
  Tutmak için yeri olmayan uzman da diskteki kaynaktan çalıştırılır, sonra
  bırakılır. Yükleme ve saklama ayrı kararlardır.
- Sabit kol: aynı toplam bütçede, görev üzerinde en fazla **tekrar erişim**
  sağlayan katman–uzman kimlikleri. İstekler soğuk ve bağımsız; ilk
  çağrı her zaman kaçırır, ön yükleme veya istekler arası taşıma yok.
  Son-çift kolu: seçilen katmanlarda sadece önceki token'ın iki uzmanı
  korunur, diğer katmanlarda hiç tutma yoktur. En yüksek tekrar yararı
  veren katmanlar eğitim görevinde belirlenir.
- Karma kol: her katmanda ya 0–8 sabit uzman ya da iki yerlik korumalı
  son çift. İki düzen aynı katmanda birleştirilmez. Tam tamsayı bütçesinde
  eğitim isabetini ençoklayan plan; bağlarda az sayıda dinamik katman,
  sonra deterministik kod sırası. Her kolda tam aynı sayıda yer ayrılır.
  XSum'da seçip WMT16'da değişmeden ölç, sonra görevleri tersine çevir.
- Ölçü: soğuk ilk yüklemeler dahil **uzman ağırlığının hazır olmadığı
  çağrı sayısı**. Adayın aynı bütçedeki iki kontrolün daha iyisine göre
  azalma oranı dört hücrenin her birinde en az %1 olursa native pilotu
  bu politika için ileri taşı. Aksi halde aynı izlerde yeni eşik/yerleşim
  arama. Her görev için tüm istekleri birim alarak 1.000 eşlenik yeniden
  örneklemede iki ayrı kontrolle farkı raporla; bunlar arşivler arası
  güvence değildir. CPU tekrar sayacı ve RTX üstünde her adımda bellekteki
  kimlikleri gerçekten güncelleyen bağımsız simülasyon her istek ve
  katmanda anlaşmalı. Bu turda ağırlık aktarım hızı, PPL veya tam model
  üretimi ölçülmez.
