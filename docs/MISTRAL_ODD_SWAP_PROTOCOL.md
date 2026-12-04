# G34 · Eşit fiyatlı tek-paket takası, yalnız eski kalibrasyon

4 Aralık 2026. Dondurulmuş G03 maskesinde aynı tek-numaralı katmanın alınmış
bir grubunu düşükte bırak, alınmamış bir grubunu üst uca çıkar. Sıfır tabanlı
gruplar. Bir karşıolguda yalnız **bir girdi konumu**, bir katman ve bu iki
grup değişir. Geri kalan maskeler sabit, sonraki aktivasyonlar yeniden
hesaplanır. Eski öğretmen makbuzundaki block-fit-inputs.i64 dosyasının ilk
16 × 64 kimliği; 0–62 girdileri ve 1–63 etiketleri. Başka panel, metin,
indirme, G33 dosyası veya yeni kalibrasyon yok.

Envanter çıktıdan bağımsız: katman 1'de 4×10, katman 13'te 3×11; kalan
tek katmanlarda ikili yok. 73 çift × 1.008 hedef. Yerel ölçü, aynı gerçek
sabit-yol MLP girdisinde SiLU(gate) × up vektörünün ilgili üst paket
ucuna göre kare hatasıdır (BF16'ya göre değil). Takas eksi sabit:
ΔSSE = çıkarılan grubun düşük-üst hatası − eklenen grubun düşük-üst hatası.
ΔNLL = takaslı gerçek sonraki-token kaybı − sabit kayıp, nat/hedef.
Ters yön: ΔSSE < −1e−8 ve ΔNLL > 1e−4. Sıfır civarını ayrı say.
Önce her çiftin 1.008 hedefteki ortalamasını, sonra iki koşulu **aynı hedefte**
karşılayan konumları ve yerel iyileşme paydasını ver. En yüksek sayıları
betimleyici örnek olarak raporla; 73 bağımsız hipotez veya dış doğrulama değil.

Bir defada çok sayıda bağımsız hedefi hesaplamak için her sorgu sadece
değişmemiş önceki KV'leri ve kendi değiştirilmiş KV'sini görür. İki katman
için ayrı klasik nedensel ileri geçiş tanığı: ilk yasal çift, sırasıyla
31 ve 62 numaralı konum; 16 geçmişte kontrol. Müdahalesiz yolun bütün
1.008 kaybı da standart tam grafiğe göre denetlenir. Tanık ΔNLL farkı
ve müdahalesiz NLL farkı en çok 5e−5 nat; aşılırsa sonuç yorumlanmaz.
Fiyat, bütünlüğü doğrulanmış kaynak, maske farkları, tam katman/projeksiyon
gezintisi, GPU 0 ve sonlu çıktılar zorunlu. Tanı üst uçları da okur;
bu bir SSD trafiği, hız veya genelleme deneyi değildir.
