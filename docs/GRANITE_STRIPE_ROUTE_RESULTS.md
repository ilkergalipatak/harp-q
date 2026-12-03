# Granite S2: aynı ek baytta bütün uzmanlar mı, uzman içi şeritler mi?

**Karar (3 Aralık 2026):** Bu ağırlık-temelli şerit seçicisini terfi ettirme. Gerçek ilk MoE katmanında yönlendiricinin ilk iki uzmanını tamamen W8 yapmak, ilk dört uzmanın yarısını W8 yapmaktan her iki eski geliştirme panelinde de daha az hata verdi. [Koşudan önce dondurulan kural](GRANITE_STRIPE_ROUTE_PROTOCOL.md). Bu sonuç bütün şerit seçicilerini dışlamaz.

## Sayısal sonuç

Tek RTX 4090 GPU 0, WSL2/ext4, sürücü 610.88, PyTorch 2.7.1+cu126, deterministik BF16 hesap. İki panel × sekiz pencere × 64 konum = 1.024 konum; aynı sekiz uzman, aynı normalleştirilmiş girdi ve BF16 router katsayıları. Referans orijinal BF16 uzmanların bu girdilerde kaydedilmiş çıktılarıdır. Ölçüt, GPU'da hesaplanan uzman çıktılarının aynı katsayılarla FP64 toplanmasından sonra yerel karesel hata toplamı (küçük daha iyi). Bu ölçüt perplexity veya üretilen token doğruluğu değildir.

| Panel | A: sabit W6 | B: ilk 2 uzman tam W8 | C: ilk 4 uzman yarım W8 | C'nin B'ye göre hata değişimi | C'nin kazandığı pencere |
|---|---:|---:|---:|---:|---:|
| A | 164,561 | **105,425** | 110,267 | **+%4,59** | 1/8 |
| B | 159,819 | **101,237** | 106,178 | **+%4,88** | 1/8 |

W6/W8 uçlarında 16.384 uzman çıktı satırı arşivdeki BF16 sözcükleriyle bit düzeyinde eşleşti. Ağırlık değişimine göre seçimde hiçbir hedef etiket, BF16 kaynak hatası veya gelecek aktivasyon kullanılmadı. C'nin iki panelde de hatayı en az %5 azaltması ve en az 6/8 pencere kazanması gerekiyordu; ikisini de geçmedi. Başka bir maske seçip aynı panelleri yeni doğrulama diye kullanma.

## Ayrı fiziksel kontrol

Üç ayrı süreç; aynı 4 GiB host sınırı, sıfır swap, 1 GiB CUDA ayırıcı sınırı ve 10 MiB faydalı GPU ağırlık önbelleği. Her panelin ilk penceresinde 32 ve 63 indeksli iki konum; panel başında cache soğuk, ikinci konumda korunur. Her kol ardışık eksik şeritleri tek O_DIRECT okumasında birleştirebilir. Tam model KV, tokenizer ve dil değerlendirmesi bu katman kontrolünde yok. Yoğun sayısal karşılaştırmada tutulan tam matrisler fiziksel okuyucuya veri olarak verilmedi.

| Dört konumun toplamı | A | B | C |
|---|---:|---:|---:|
| Temel W6 dosya okuması / H2D | 44.236.800 / 38.338.560 B | aynı | aynı |
| İstenen / okunan ek faydalı ağırlık | 0 B | 3.145.728 B | 3.145.728 B |
| Ek dosya / ek H2D | 0 / 0 B | 3.670.016 / 3.145.728 B | 3.670.016 / 3.145.728 B |
| Ek okuma çağrısı | 0 | **16** | **87** |
| Önbellek / CUDA reserved zirvesi | 10 / 68 MiB | 10 / 68 MiB | 10 / 68 MiB |
| Başlangıçta okunan paket indeksi + politika | 65.536 B | 65.536 B | 65.600 B |

Temel W6 her kolda 180 dosya okuması gerektirdi. Önbellek hit/eviction ve fiilen istenen her ofset/miktar ayrı bir LRU yeniden oynatması ile karşılaştırıldı. 12/12 tek-token karışım çıktısı, geniş sayısal panelden ayrı hesaplanan tek-token referanslarıyla eşleşti. Girdi ve seçim kayıtları deney kontrol verisidir; H2D sayacı yalnız ağırlık gövdelerini içerir. Dosya baytları NAND sayacı değildir. 16 yerine 87 çağrı ölçtük; gecikme ölçmediğimiz için bunu hız oranına çevirmiyoruz. Colibri veya özgün PagedMoE çalıştırılmadı.

## Tekrar ve kanıt

WSL Granite kökünde `progressive-1/stripe-s2.fLEDW3`. [SHA-256 listesi](evidence/granite-stripe-route.sha256) üst dizine göredir. `source.sha256` çalışan kaynakları, her iki sayısal panelin pinleri de ekranlama kodunda önceki yayına bağlı girişleri doğrular. İlk başlatıcı bir fazla komut argümanı yüzünden model çalıştırmadan durdu; düzeltmeden önce hiçbir kol dosyası oluşmadığı kontrol edildi. Çalışan sürüm ayrı `launcher-repair` dizininde; eski kayıtların üzerine yazılmadı.

Sabit verilerle yeni bir komşu çalışma dizinine betikleri ve güncel iki Python modülünü yerleştirip [başlatıcıyı](../scripts/launch_granite_stripe_route.sh) önce `screen`, sonra `live` ile çağır. Arşivli çalışma dizininde yalnız denetimi yeniden yapmak için:

```sh
python3 audit_granite_stripe_route.py . | cmp - report.json
```

[Ekranlama ve oracle](../scripts/granite_stripe_route_screen.py) · [gerçek dosya/GPU yolu](../scripts/granite_stripe_route_live.py) · [bağımsız trafik denetimi](../scripts/audit_granite_stripe_route.py).
