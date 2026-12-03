# Mistral: katmanlar arasında ek paket bütçesi taşımak ne kazandırdı?

**Karar (3 Aralık 2026):** Tek bir tokenın sabit bayt bütçesini katmanlar arasında taşımak, sabit maskeye göre toplam yerel hatayı azalttı. Fakat geleceği görmeyen ilk kural çift numaralı katmanları kötüleştirdi ve **önceden belirlenen eşiği geçmedi**. Aynı veride maskeyi ayarlayıp tekrar sınamayacağız.

## Neyi değiştirdik?

Yoğun Mistral-7B'nin 32 katmanında gate/up çarpımına ait 14'er grup var (448 karar). Ek paket fiyatı katmana göre 987.136 veya 1.101.824 bayt. Token başına tavan **229.462.016 ek bayt**; bu, tüm modelin disk trafiği veya VRAM kullanımı değil. WSL üzerinde mevcut, kimliği doğrulanmış sabit aktivasyon kayıtlarını kullandık: 1.024 konumla grup ortalamaları öğrenildi; sonraki 1.024 konum iki ardışık 512'lik yarıda skorlandı. Bu geliştirme verisi önceki çalışmalarda da kullanılmıştır.

Kontrol, öğrenme bölümünde aynı tavanla en iyi bulunan sabit maskedir (217 grup). [G03](MISTRAL_PAID_QUOTA_PROTOCOL.md) dinamik alıcıyı katman başına sabit grup sayısıyla sınırlıyordu. Burada **token başına toplam maliyet** sınırlı; her katmandaki sayı değişebiliyor. Metrik, yükseltilmeyen gate/up gruplarındaki **yerel karesel hata toplamı**. Aşağıda pozitif oran sabit maskeden daha az hata demektir.

| Seçici | İlk 512 | Son 512 | Toplam hata | Kontrole göre toplam azalma |
|---|---:|---:|---:|---:|
| Öğrenme bölümünde seçilen sabit maske | — | — | 26.294,70 | — |
| Tüm katmanların **gerçek** hatasını önceden bilen en iyi seçim | %10,04 | %10,87 | 23.548,42 | %10,44 |
| Yalnız o anda ulaşılabilen bilgiyle katman katman karar | %6,13 | %7,12 | 24.555,19 | %6,62 |

İkinci satır iki fiyatlı kesin optimizasyon; her tokenın optimumu ters yönde bağımsız sayımla doğrulandı. Son satır mevcut katmanda zaten hesaplanan düşük hassasiyetli ürün enerjisini kullanır; sonraki katmanlar için yalnız öğrenme ortalamalarını bilir. Her adımda **sadece mevcut katman** için seçtiği ek paketlerin bedelini düşer. Skorlamadan önce seçim maskeleri ayrı süreçte donduruldu. Her iki yaklaşımda 1.024/1.024 konumda katman kotaları sabit maskeden farklıydı. Gerçekçi kuralın kullanmadığı bütçe 0–847.872 B/token (ortalama yaklaşık 51,9 kB); hiçbir token tavanı aşmadı.

## Neden ilerletmedik?

Kuralın her yarıda en az %5 iyileştirmesi **ve** tek/çift katmanların hiçbirinde kötüleşmemesi gerekiyordu. Çift katmanların hatası **%5,21 arttı**; tek katmanlarınki **%14,03 azaldı** (katmanlar 0'dan sayılır). Bu farkın ne kadarının *kaç pakete izin verildiğinden* kaynaklandığını anlamak için, skordan sonra, maskeyi değiştirmeden ikinci bir hesap yaptık:

| Katman ailesi | Sabit sayı → seçicinin ortalama sayısı (aralık), token başına | Sabit hata | Gerçekçi seçimde hata | Aynı gerçekçi sayılarda kusursuz grup seçilse | Sabit sayılarda kusursuz grup seçilse |
|---|---:|---:|---:|---:|---:|
| Çift (0, 2, …) | 84 → 83,84 (70–101) | 10.127,51 | 10.655,50 | 10.246,77 | 9.900,27 |
| Tek (1, 3, …) | 133 → 133,09 (117–145) | 16.167,19 | 13.899,69 | 13.526,87 | 13.834,89 |

Bir aile içinde bütün paketler aynı fiyatlı. Her token için o aileye gerçekte verilen sayı sabitlenince, en büyük gerçek hatalara sahip o kadar grubu almak ulaşılabilecek en düşük hatayı verir. **Çift katmanlarda kusursuz seçim bile sabit maskeden %1,18 daha kötü:** gerçekleşen paket sayılarıyla yalnız grupların sırasını düzeltmek yetmezdi. Gözlenen %5,21 kaybın kalan yaklaşık **4,04 yüzde puanı** aynı sayılarda hangi grupların alındığıyla açıklanabilir. Ortalama 84'e çok yakın olması yanıltıcı: bütçenin hangi tokena ne zaman verildiği önemli. Bu son hesap sonradan yapılmış bir tanıdır; yeni seçim kuralı veya bağımsız doğrulama değildir.

## Bu sonuç neyi göstermiyor? Sıradaki deney ne?

Kaydedilmiş aktivasyonları yeniden oynattık; seçimin değişen gizli durumlardan ileriki tokenlara etkisi, ek paketlerin canlı maliyeti, perplexity ve uçtan uca GPU gecikmesi **ölçülmedi**. Basit aranabilir bir paket okuyucusu da aynı maskeyi kullanabilir. Sonuç HARP-Q'nun llama.cpp veya Colibri'den hızlı olduğunu göstermez.

Bir sonraki Mistral deneyi için farklı bir karar sınanmalı: iki katman ailesinin bütçesini koruyup her ailenin **kendi katmanları arasında** aktarım yapmak. Önce ayrı geliştirme girdilerini ve bütçe/alt grup eşiklerini sonuçları açmadan sabitle. Orada geçerse gerçek tam modelde kendi aktivasyonlarıyla NLL/PPL ve aynı metinde native Q4_K_M'ye karşı dış kalite sınırı; ancak sonra iki bellek bütçesinde canlı I/O ve gecikme. Marian ve Granite için yeni yayın panelleri bu koşula bağlı.

## Tekrar ve kanıt

[Üst sınırın ön kaydı](MISTRAL_TOKEN_RATE_BOUND.md) · [gerçekçi seçicinin ön kaydı](MISTRAL_CAUSAL_RATE.md) · [bu koşunun 14 SHA-256 kimliği](evidence/mistral-token-causal-rate.sha256) · [girdi ve sabit maskenin kimlikleri](evidence/mistral-paid-quota.sha256). Büyük diziler Git'te değil. WSL arşivinde iki liste de `online-lease.5elRAF` dizinine göredir; yeni çalışma alanı `token-rate.kcdrbE`, G03 sabitleri `paid-quota.cwUWcy`.

Yalnız arşivi doğrulamak için iki listeyi bu ortak dizinden `sha256sum -c <liste>` ile ayrı ayrı kontrol et. Tekrar hesap için orijinal WSL fiziksel deney çalışma dizininden (`physical.bkW0Fq`), aynı kaynakları içeren **yeni, boş sonuç dizini** ve mevcut deney Python ortamını kullan. Başlatıcıların üst dizini mevcut girdi dosyalarını barındırır; `$py` ve `PYTHONPATH` önceki deney ortamından dışa aktarılmış olmalı. Önce [üst sınırı](../scripts/launch_token_rate_bound.sh), sonra [ayrı tahmin ve skorlama süreçlerini](../scripts/launch_causal_rate.sh), son olarak [sabit sayılardaki açıklama denetimini](../scripts/report_causal_rate.sh) `bash <yeni-dizin>/<başlatıcı> <paid-quota.cwUWcy-mutlak-yolu>` ile çalıştır. Betikler eski sonuçları ezmez; üç sonuç JSON'u ikinci hesapla bayt düzeyinde karşılaştırılır.
