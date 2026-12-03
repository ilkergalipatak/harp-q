# Dense Mistral: korumalı paketleri tek token için gerçekten satın alma

[Önceki prova](MISTRAL_PROTECTED_REHEARSAL.md) düşük ürünleri toplu hesaplamış, sonra ayrı denetçi **tüm** üst uçları açmıştı. Bu kez soru farklı: bir tek token için kararı o an verip yalnız seçilen üst paketleri açtığımızda, hem gerçek dosya izi hem nihai gate/up ürünü bağımsız hesapla eşleşiyor mu?

**Sınır:** Mistral-7B-v0.1'in 32 decoder katmanının MLP gate/up kısmı. Her katmanda 14 grup, grupta 1.024 ürün. Girdi, [G17'nin özgün BF16 öğretmeninden](MISTRAL_PROTECTED_REHEARSAL.md) eski fit kısmına ait dört sabit konum: 0, 511, 512, 1023. İstekler batch=1, ağırlık cache'i olmadan ayrı yürür. Bir katmanın ürünü sonraki katmanın öğretmen girdisini değiştirmez; bu, tam-model serbest decode değildir. Yeni panel, yayın rezervi, etiket veya yeni indirme yok.

1. Seçici her katmanın 14 ödenmiş düşük ucunu okuyup GPU'da hesaplar. Çift katmanda taban+orta, tek katmanda yalnız taban zorunludur. Seçimden sonra elde tutulan aynı grubun önekiyle yalnız seçilmiş üst paket açılır; zorunlu paket tekrar okunmaz. Sıradaki katman başladığında önceki grubun ağırlığı tutulmaz. Tarife G11'dekiyle aynıdır: token başına 84 çift + 133 tek ek paket.
2. `O_DIRECT` ile hizalı dosya okumalarının grup, aşama, ofset, uzunluk ve **sıra** izini sakla. Beklenen iz her katmanda önce zorunlu paketler, ardından seçilenlerin ek paketleri; her isteğin başında bir indeks okuması vardır. Gerçek byte toplamını indeks + zorunlu + ek olarak ayır. Açılmış paketlerin CPU→GPU gövde baytını ayrı say. Uygulama okuması WSL sanal diskinin altındaki fiziksel NAND sayacı değildir.
3. Ayrı süreçte native Q4_K_M GGUF'den scale/minimum ve nibble alanlarını aç; dondurulmuş kalibrasyonla iki hassasiyet ucunu tekrar oluştur. HARP-Q paketleri burada açılamaz. Dört tokenın her birinin 448 kararını bağımsız tek-token seçicisiyle kur. Nihai 1.024 boyutlu ürünlerin her grubunda bit düzeyinde eşitlik iste; izler de bağımsız indeks hesabıyla aynı olmalı. Geçmezse karar, iz veya sayısal çıktıdan hangisinin uyuşmadığını bildir.

Bu deney algoritmanın paketleri gerektiğinde okuyabildiğini sınar; dil kalitesi, tüm modelin toplam SSD bayt/token'ı, rakibe göre hız ve üretim gecikmesi ölçütleri değildir.

**Aynı çıktılı mekanizma kontrolü.** [Mevcut aranabilir banka](MISTRAL_MIDDLE_SEEKABLE.md) hiç yeniden paketlenmeden aynı dört tek-token isteğini çalıştırır. Önceden birleştirilmiş gruplarda taban uzantısı yüksek uç için de yeterlidir; seçilmeyen ama gelen üst bitler zorunlu dosya trafiğine dahildir. Diğer gruplarda yalnız seçilenler ek uzantıyı okur. Seçim yeniden aynı düşük üründen yapılır, split maskesi önceden verilmez. Beklenen: dört maske ve **tüketilen** ürünler birebir eşit. Ancak bundan sonra gerçekleşen dosya ve H2D gövde baytları kıyaslanabilir. Aranabilir kontrol bir HARP-Q yerleşimidir, özgün Colibri, llama.cpp veya PagedMoE motoru değildir.

## Ölçülen split yolu

WSL2 GPU 0, RTX 4090, PyTorch 2.7.1+cu126 / CUDA 12.6; deterministik FP32, TF32 kapalı, süreç başına 4 GiB takassız host sınırı ve 4 GiB GPU ayırıcısı sınırı. Ekonomi burada hız değil; zamanlama, ısınma veya p95 ölçülmedi.

| Bir tek-token isteğinde, gate/up banka kapsamı | Bayt |
|---|---:|
| İndeks | 73.728 |
| Zorunlu kodlanmış paketler | 1.312.890.880 |
| Seçili 217 ek paket | 229.462.016 |
| **Toplam gerçekleşen hizalı dosya okuması** | **1.542.426.624** |
| Açma sonrası H2D ağırlık gövdesi | 1.654.718.464 |

Dördünün de maliyeti aynı, maskeleri farklı. Aile içindeki grupların aynı ücretli olması nedeniyle, bu bankada bu kotalarla bir paketi aynı aileden başka bir paketle değiştirmek **dosya baytını azaltmaz**. Seçimin burada sağlaması gereken yarar aynı baytta daha iyi model çıktısıdır; henüz ölçülmedi. İlk istekte WSL süreç okuma sayacı 1.569.046.528 B, kalan üçünde doğrudan okuma toplamıyla aynıydı. İlk istekteki fazlalığı paket okuması saymadık. Split sürecinin CUDA reserved zirvesi 316.669.952 B; **tam model belleği değil**.

Seçicinin 448 kararı her pozisyonda özgün GGUF kontrolüyle eşleşti. Toplam 1.792 gate/up grup ürünü, yani 1.835.008 FP32 değeri kapsayan grup özetleri bit eşit. Eski toplu G16 seçimlerinden bu dört konumda değişen karar sayısı 0. Bu, diğer 1.020 konumda veya modelin kendi yörüngesinde eşitlik garantisi vermez.

## Aynı sonuç için iki gerçek okuyucu

Her satırda split okuyucunun değerleri sabit: dosyadan 1.542.426.624 B, H2D 1.654.718.464 B, indeks dahil 890 doğrudan okuma çağrısı. Aranabilir okuyucunun da dört maskesi, yerel ürünleri ve indeks/okuma izleri doğrulandı.

| Eski fit konumu | Aranabilir dosya (B) | Aranabilir H2D (B) | Aranabilir okuma çağrısı | Split dosya avantajı¹ |
|---:|---:|---:|---:|---:|
| 0 | 1.545.953.280 | 1.659.764.736 | 454 | %0,228 |
| 511 | 1.549.602.816 | 1.663.500.288 | 457 | %0,463 |
| 512 | 1.543.979.008 | 1.657.798.656 | 452 | %0,101 |
| 1023 | 1.550.475.264 | 1.664.352.256 | 458 | %0,519 |

¹ (Aranabilir − split) / aranabilir. Dört isteğin toplamında split **20.303.872 B (%0,328) daha az dosya**, **26.542.080 B (%0,399) daha az H2D** gerektirdi. Açıklama: aranabilir bankanın 217 önceden birleştirilmiş yüksek grubu ile bu tokenların satın alma maskeleri büyük ölçüde örtüştü. Yalnız 5, 8, 3 ve 9 ayrı yükseltme gerekti; aynı sayıda önceden birleştirilmiş yüksek uç kullanılmadan taşındı. Bu, güçlü kontrolün neredeyse aynı baytla çalışabildiğini gösterir. Split ise neredeyse iki kat çağrı yaptı. **Bu deneyden hızlanma, istatistiksel genelleme veya yayın için performans üstünlüğü çıkmaz.** Tekil çağrıları birleştirme ya da örtüştürme ancak aynı çıktılarla zamanlanmış ölçümde sınanabilir.

Tüm grupları üst uçta çalıştırmak split indeksine göre 1.780.891.648 B tutardı; seçici bunun %13,39 altındadır. Bu son sayı **katalog karşı-olgusudur**, bir üçüncü GPU koşusu değildir; ayrıca tüm yüksek uçlarla aynı sayısal kaliteyi garanti etmez. Eşit çıktı için uygun gözlenen fark %13,39 değil, yukarıdaki **%0,328**'dir.

## Tekrarlama düzeni

WSL'deki `protected-rate.ssFVOD/jit.OWTMUF` iş alanında split, `control/` içinde aranabilir okuyucu ve son denetim bulunur. Buradan [15 SHA-256 kimliğini](evidence/mistral-protected-jit.sha256) `sha256sum -c` ile doğrula. Ham ağırlık veya aktivasyon Git'e girmez. Yeniden çalıştırırken kayıtların üzerine yazma: yeni bir deney dizini kullan, fiziksel Mistral bankasını çalışma dizini olarak koru.

1. Yeni deney dizinine [split çalıştırıcısını](../scripts/run_protected_jit.py), [başlatıcıyı](../scripts/launch_protected_jit.sh), `src/harpq/protected_rate.py` ve `src/harpq/protected_jit.py` koy. Orijinal fiziksel banka ortamında başlatıcıya sırasıyla G13 `normalized-input/fit` dizinini ve G17 `capture2/capture-fit` dizinini ver. İkinci süreç özgün GGUF tanığıdır. Tamamlanmış `oracle.json` SHA'sını kaydet.
2. `control/` altına [aranabilir çalıştırıcıyı](../scripts/run_protected_seek.py), [başlatıcısını](../scripts/launch_protected_seek.sh) ve `src/harpq/protected_seek.py` koy. Başlatıcı argümanları: split deney dizini, fit dizini, capture dizini ve bağımsız oracle SHA'sı. Bu aşama eski bankayı değiştirmez. `seek.json` SHA'sını kaydet.
3. Aynı `control/` altına [CPU denetçisi](../scripts/audit_protected_jit_pair.py) ve [başlatıcısını](../scripts/launch_protected_jit_audit.sh) koy. Argümanlar: split deney dizini, G16'nın `geom/run/mask.npy` dosyası, seek SHA'sı. Rapor her iki gerçek dosya izini, maskeleri, H2D maliyetini ve kayıt kimliklerini yeniden denetler.
