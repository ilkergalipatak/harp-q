# G30 — Mistral-7B: sabit paket bütçesinde yeni 16 belgenin sonucu

**3 Aralık 2026 — G11 adayı geçmedi.** Aynı sayıda ve aynı fiyatta ek paket satın alan sabit maskeye karşı, katmanlar arasında seçim yapan kural toplam yerel hatayı %8,09 azalttı. Ancak çift numaralı katmanlarda hata %1,42 arttı. [Ön kayıt](MISTRAL_PROTECTED_RATE_PROTOCOL.md) her iki yarıda en az %5 kazancı **ve** her iki katman grubunda kötüleşmeme şartını birlikte arıyordu.

| Sabit maskeye göre ödenmeyen yerel karesel hatadaki azalma | Sonuç | Ön koşul |
|---|---:|---|
| İlk 8 belge / 512 konum | %8,1373 | ≥%5: geçti |
| Son 8 belge / 512 konum | %8,0425 | ≥%5: geçti |
| Çift katmanlar (0, 2, …, 30), tüm belgeler | **−%1,4228** | ≥%0: geçmedi |
| Tek katmanlar (1, 3, …, 31), tüm belgeler | %13,5233 | ≥%0: geçti |
| Token başına çift/tek ek paket ve marjinal ücret | 84/133; 229.462.016 B | 1.024/1.024 tam eşleşme |

Azalma, her alt kümede `1 − adayın hata toplamı / sabit maskenin hata toplamı` olarak hesaplandı; belge yüzdelerinin ortalaması değil. Tüm konumlarda toplam SSE sabit maskede 25.688,2553; adayda 23.609,9769; gerçek hatayı önceden bilen fakat aynı kotaya bağlı erişilemez en iyi seçimde 22.953,1718. Bu ölçü sabit BF16 girdilerde MLP'nin gate/up ürününe ait. **PPL, NLL, serbest üretim doğruluğu veya gecikme değil.**

## Hangi veri ve hangi GPU yolu kullanıldı?

1. Yalnız [sabit WikiText validation dosyası](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet) indirildi: 657.209 B, SHA-256 `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`. Yalnız çakışma kontrolünde kullanıldı, skorlamada değil. Yeni model, shard veya başka veri indirilmedi.
2. [Eski kaynak dışlamalarından](MISTRAL_PROTECTED_RATE_PREFLIGHT.md) kalan 94 eğitim makalesinin ön kayıtlı ilk 16'sı, her birinin ilk 64 tokenı. Kontrol edilen eski kaynaklarda **0 çakışma**; yeniden seçim yapılmadı. Çekiliş makbuzu, skor ve aktivasyon açılmadan ayrı süreçte yazıldı. Bu, modelin ön eğitimindeki metinlerle ayrıklık iddiası değildir.
3. WSL2/ext4, tek RTX 4090 (GPU 0), sürücü 610.88, PyTorch 2.7.1+cu126 / CUDA 12.6. Host süreçleri 4 GiB, takassız. Orijinal BF16 öğretmenden 32 katmanın girdileri yakalandı; ayrılmış GPU bellek zirvesi 14.738.784.256 B. Bu, JIT okuyucunun bellek gereksinimi değildir. Gerçek veri 16×64; [prova](MISTRAL_PROTECTED_REHEARSAL.md) ile aynı GPU çarpım geometrisi için eklenen sıfır satırlar puanlanmadı.
4. İlk işçi yalnız izinli düşük aşamaları okudu (taban/orta/son: 448/224/0; 1.423.966.208 B) ve 1.024 maskeyi mühürledi. Ondan sonra ayrı hata işçisi 448/448/224 okuma (1.893.728.256 B) ve 128 bağımsız native uç kontrolüyle yerel hataları ölçtü. Bunlar tüm panel için ölçüm bankasının baytlarıdır; token başına marjinal tarife veya fiziksel NAND trafiği değildir.
5. Son işçi her maskeyi tek-token referansıyla yeniden kurdu. Ayrı bir CPU hesabı kaydedilen hata, maske, sabit kontrol ve fiyat dizilerinden iki yarıyı, iki katman grubunu, her konumun ücretini ve olumsuz kararı yeniden doğruladı.

**Karar:** Bu 84/133 seçicisini kapat. Aynı panelde eşik veya maske ayarlayıp tekrar doğrulama yapma. Bu adayla tam-model dil testi, Marian veya Granite yayın paneli açılmadı. [G29'un eşit marjinal fiyattaki taşıma hızlanması](MISTRAL_PRICED_WIRE.md) ayrı bir sonuçtur; burada bir dış motorla kıyas yapılmadı.

**Tekrar denetimi:** WSL deney kökünde `protected-rate.ssFVOD/wiki-validation-input/g11.gixePo` içinden [12 kanıt dosyasının](evidence/mistral-protected-fresh.sha256) özetlerini `sha256sum -c <liste>` ile doğrula. `panel/seal.json` çekilişi, `capture/capture.json` 32 katmanı, `screen/policy.json` seçimleri, `screen/error.json` ölçümü ve `screen/audit.json` kararı bağlıyor. Model ağırlıkları, metinler, token dizileri ve aktivasyonlar Git'e eklenmedi.
