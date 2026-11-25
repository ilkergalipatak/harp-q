# Mistral-7B: eşit SHA uygulamasıyla gerçek açılış kontrolü

Önceki [iki kollu deney](LAZY_OPEN_GATE.md), isteğe bağlı doğrulamanın
ilk tokenı erkene aldığını fakat sıcak tokenı yavaşlattığını gösterdi.
Tam taramanın SHA uygulaması farklıydı. Bu deney iki etkiyi ayırır:

- **Portable:** önceki ölçümde kullanılan kütüphane, bütün v2 pack'lerde
  PicoSHA2; doğrulamama veya cache'ten önceki sonucu kullanma yok.
- **Fast:** aynı 64 KiB tampon, aynı dosya, ofset ve tam içerik kontrolü;
  yalnız v2 pack taraması OpenSSL EVP kullanır. V1 ve indeks kontrolleri değişmez.
- **Demand:** fast ile aynı CUDA kütüphanesi. Güvenilen tablo sonunda değil,
  açılışta kontrol edilir; payload her gerçek SSD okumasında GPU öncesi
  doğrulanır. Eksik zorunlu paket yine açılışı engeller.

**Birincil protokol:** 2, sonra 4 GiB no-swap cgroup; tek RTX 4090'da
2.560 MiB MPS tavanı; ayrı süreç ve doğrulanmış soğuk özel dosyalar.
Aynı on altı giriş (8+8), dört greedy çıktı. Sıra her bütçede
portable/fast/demand ve tersidir. Aynı-budget logits ve aktarım planı
değişmemeli. Açılış, ilk token, gerçek dört tokenın her birine ulaşma
süresi ve devam tokenları ayrı raporlanır. Fast eksi demand farkı **tüm
doğrulama politikasının** etkisidir; saf SSD servis süresi değildir.
Kısa protokol için dört gözlenen noktadan ilerisi tahmin edilmeyecek.

**İkincil uzun istek protokolü (uzun koşular başlamadan sabitlendi):** yeni
model/istem seçmeden aynı 2 GiB zarfında fast/demand/demand/fast. Her
üretim ilk EOS'ta veya 32 yeni tokenda durur. EOS gelirse başka prompta
geçilmez. İlk token, son token, her gerçek tokenın kümülatif süresi ve
iki yöntem arasındaki ilk sıra değişikliğinin token konumu raporlanır.
Tüm yol için prefix, aligned SSD, H2D ve GPU KV geometrisini kontrol et;
bayt düzeyinde aynı native logits ve KV paylaşmayan bağımsız yoğun
kuantize yürütmeyle karşılaştır. Tamamlanmayan koşu ölçüm olarak
kullanılmaz. Bu bir uzunluk kontrolüdür, yeni bir dil kalitesi,
çok-kullanıcılı throughput veya iki farklı GPU sonucu değildir.
