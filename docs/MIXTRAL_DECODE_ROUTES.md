# Gerçek Mixtral üretiminde iki uzman oturumu ne kadar işe yarayabilir?

## Ölçümden önce sabitlenen protokol

[XSum](https://huggingface.co/datasets/marsggbo/xsum_mixtral8x7bInstructv0.1_token_patterns/tree/ae3352654578e625d6140b4767b69872a39dab1a)
ve [WMT16](https://huggingface.co/datasets/marsggbo/wmt16_mixtral8x7bInstructv0.1_token_patterns/tree/0eb8b39bdcd38f52cd5ea9944745f6a4df358963)
yayımlarının tüm satırları: Mixtral-8×7B-**Instruct**-v0.1, 32 katman, top-2/8.
Önceki WikiText kaydı **base** modelin ön dolumuydu; aynı çalışma değiller.
Bu kez yalnız `decode_ids` ve `decode_pattern` kullanılacak; tahmin edilen
yönlendirmeler, girdi metni ve girdi rotaları analiz edilmeyecek.
[Yayımcının toplama kodu](https://github.com/expertflow-dac/expertflow/blob/05fe01591c0abe7b0ac0669ad917b4b2484d98e5/preprocess/gen_decode_pattern.py)
modelin örneklediği tokenı tekrar modele verir; ilk forward'ı ayrı tutar.
Bu kod veri şemasını açıklıyor; arşivin tam olarak bu commit/model hash'iyle
oluşturulduğunu ileri sürmüyoruz. Kaynak model HARP-Q üzerinde çalıştırılmadı.

- İstek ve katman sınırını geçme. İki koltuk **katman başına**; 32 katmana
  yalnız iki paylaşılan koltuk değil. Her istek boş başlar. İlk içerik
  konumu açılış sayısına girer, geçiş paydasına girmez. Birincil panel
  ilk EOS (ID 2) ve sonrasını çıkarır: servis normalde EOS'u sonraki
  forward'a sokmaz. İkincil panel yayımlanmış 16 adımın tamamını kullanır.
- Normal LRU ile şimdiki iki uzmanı korumayı kıyasla. Paydaları ayır:
  katman geçişlerinin kaçında bir açılış önlenir; bir veya daha çok
  katmanda fırsat olan decode geçişi yüzdesi; korumasız toplam açılışlara
  göre azalma (soğuk ilk konum dahil). Ayrıca 32 katman toplamını ve
  dağılımını sakla. Fırsat sayısını milisaniye veya SSD baytı diye sunma.
- CPU'nun iki küme kesişimi ve min/max hesabını, RTX 4090'da 28×28
  çift için ayrı oturum simülasyonundan üretilen tabloyla her pozisyon
  ve katmanda doğrula. Her iki kümenin bütün satırları ve beş kaynak
  SHA-256 doğrulanmazsa birleşik bir başarı raporu verme.
- Gerçek aktarım kontrolü: her kümenin ilk dosyasının **ilk isteği**, katman
  **0**, ilk EOS öncesi tüm pozisyonlar. Boş cache ile açık/kapalı iki ayrı
  native süreç, W6, oturum başına GPU'da 256 MiB, RAM ağırlık cache'i yok.
  Her adımın oturum açılışı, paket SSD/H2D ve çıktı eşitliği simülasyonla
  sınanacak. Sayısal değerler yerel eğitilmiş Mistral-7B FFN'leri ve
  kontrollü aktivasyon/gate; özgün Mixtral ağırlıkları değil. Bu iki
  sıra için saat raporlanmayacak; iki istek bir servis benchmarkı değildir.
