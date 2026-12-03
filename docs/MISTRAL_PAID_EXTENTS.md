# Daha az baytı daha çok çağrıyla okumak zorunlu mu?

[G19'da](MISTRAL_PROTECTED_JIT.md) iki okuyucu aynı MLP ürünlerini verdi. Split biraz daha az bayt aldı, fakat indeks dahil 890 doğrudan okumaya karşı aranabilir okuyucu 452–458 çağrı yaptı. Bu farkın ne kadarı paket biçiminden, ne kadarı ardışık paketleri teker teker istemekten geliyor?

**Girdi:** değiştirilmemiş iki fiziksel banka ve G19'un dört gerçek izinde seçilmiş tam uzantılar (eski fit konumları: 0, 511, 512, 1023). En fazla **8 MiB**, 4096 B hizalı tek okuma tamponu. Yalnız aynı dosyada ve aynı katmanda **tam bitişik** uzantılar birleştirilebilir. Zorunlu önekler bittikten sonra isteğe bağlı aşamaya geçilir; iki token, iki katman, iki paket dosyası veya karar sınırı arasında birleştirme yok. Ortadaki bir seçilmemiş bayt bile aralığa eklenemez. Her bireysel paket tek bir birleşik okuma içinde kalır. İndeks ayrı okunur. Kural her iki okuyucuda aynıdır.

| Eski konum | Split: tekil → birleştirme planı | Aranabilir: tekil → birleştirme planı |
|---:|---:|---:|
| 0 | 890 → 234 | 454 → 258 |
| 511 | 890 → 231 | 457 → 261 |
| 512 | 890 → 230 | 452 → 256 |
| 1023 | 890 → 233 | 458 → 260 |

[Planlayıcı](../src/harpq/paid_extents.py) yalnız istenen uzantıları kullanır. G19 izleri gerçekleşmiş olmakla birlikte bu tablonun sağ tarafı ilk olarak **çevrimdışı plan** olarak hesaplandı. En büyük planlanan okuma split'te 7.897.088 B, diğerinde 8.237.056 B. Birleştirme, bir istek için gereken dosya baytını değiştirmez.

[Fiziksel tekrar](../scripts/replay_paid_extents.py) için başarı ölçütü: iki bankanın gerçek indekslerini doğrula, her plan satırı için gerçekten bir `preadv(O_DIRECT)` yap; her alt parçanın boyut, ofset ve SHA-256'sını ayrı doğrula. İki kol ve dört istekte **tek bir ek veya eksik bayt olmadan** çağrı sayıları yukarıdaki planla aynı olmalı. Maliyet, dosya/okuma ve en çok 8 MiB okuma halkası ile ilgilidir; açılmış öneklerin ayrı çalışma belleği bunun içinde değildir. Bu tekrar maske **yeniden seçmez**, GPU'da decode yapmaz ve hız ölçmez. Canlı motorda düşük ön hesaplama → kesin karar → geç gelen üst paket sırası ve iki koldaki eşit çıktı korunmadan hız iddiası yapılamaz.

**Sonuç — fiziksel tekrar geçti.** Tablonun sağındaki değerlerin tamamı gerçek sistem çağrılarında görüldü. Dört isteğin toplamı split'te **3.560 → 928**, aranabilirde **1.821 → 1.035** çağrı. İndeksler dahil 5.381 alt aralığın tümü doğru dosya/ofset/boyut ve SHA-256'yla eşleşti. Her iki kolda her istekte WSL süreç okuma sayacı ödenen dosya baytlarına eşitti; iki okuyucunun orijinal bayt farkı değişmedi. 1 GiB takassız CPU cgroup'unda host peak 18.857.984 B. Bu, split çağrı fazlalığının *bu kayıtlar için* zorunlu olmadığını gösterir; canlı üretimin hızlandığını göstermez.

İlk başlatıcı yanlış bir Python argümanı verdi; `coalesced/replay.json` sıfır bayt kaldı, veri okunmadı. Eski çıktı korundu. Doğrulanan tekrar ayrı `verified-range/` dizininde. [Başlatıcı](../scripts/launch_paid_extents.sh) ve [aralık planlayıcısı](../src/harpq/paid_extents.py) burada [fiziksel tekrar koduyla](../scripts/replay_paid_extents.py) yan yana; üst dizinde `quote_protected_extents.py` ve `cost-quote.json` bulunur. Fiziksel banka çalışma ortamında `bash <yeni-tekrar-dizini>/launch_paid_extents.sh <G19-dizini>` olarak çalıştır. Mevcut sonuçların üzerine yazma. [Kanıt kimlikleri](evidence/mistral-protected-generation.sha256).
