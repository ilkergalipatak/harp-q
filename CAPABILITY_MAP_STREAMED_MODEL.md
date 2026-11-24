# Gerçek model için GPU'da kalan aktivasyonlar — kapsam haritası

Tarih: 2026-11-03. Durum: **MODÜL SINIRLARI VE SIRA ONAYLI.**
Kullanıcının sonraki “Tamam devam et” yanıtı iki modüllü kapsam haritasını onayladı.
Kullanıcı gerçek model bağlantısının uygulanmasını ve RTX4090'da denenmesini istedi.
Bu belge hedefi değiştirmez; iki bağımsız doğrulanabilir yeteneğin sınırını kaydeder.
Güncel uygulama ve test durumu `docs/HANDOFF.md` ve `tasks/todo.md` içinde izlenir.

2026-11-24 güncellemesi: birinci modülün yedi kabul kapısı tamamlandı;
[ölçümler ve kapsam](docs/DEVICE_PROJECTION.md). Aşağıdaki ilk inceleme notları
2026-11-03 tarihlidir. İkinci modülün [tam model pilotu](docs/STREAMED_TINYLLAMA_PILOT.md)
22 katman ve dokuz koşulda test edildi.

| Sabit modül kimliği | Sorumluluk | Bağımlılık |
|---|---|---|
| `device-projection` | Mevcut v2 demand-cache hesap yoluna GPU girdisi/GPU çıktısı sınırı; tensor sahipliği, cihaz/thread, producer/consumer stream sırası, tamamlanma ve hata semantiği. | Mevcut `CachedChunkSession`, v2 reader, CUDA packet pool, GEMV ve RAM/SSD yolu. |
| `streamed-tinyllama` | Bu sınırı mevcut TinyLlama'nın projeksiyonlarına bağlama; inference yolunda tüm dense projeksiyon ağırlıklarını materialize etmeden çalıştırma; ortak ağırlıklar, KV ve cache bellek hesabı; gerçek model doğrulama. | `device-projection`, mevcut yerel TinyLlama config/tokenizer ve doğrulanmış v2 ağırlıkları. |

Uygulama sırası: **device-projection → streamed-tinyllama**.
Test/ölçüm araçları bu modüllerin doğrulamasıdır; ayrı ürün veya genel serving katmanı değildir.
İlk modülün `docs/SPEC_DEVICE_PROJECTION.md` sözleşmesi kullanıcının “onaylıyorum” yanıtıyla
onaylandı. `tasks/plan.md` ve `tasks/todo.md` içindeki DP0–DP8 uygulama planı/görevleri
2026-11-04 tarihinde birlikte onaylandı; güncel ilerleme bu dosyalarda izlenir. İkinci modülün
[sözleşmesi](docs/SPEC_STREAMED_TINYLLAMA.md) 2026-11-24 tarihinde onaylandı.
Bu harita modül sözleşmelerinin
veya uygulama görevlerinin yerine geçmez. Modül sınırı onayı, yazılmamış kodun doğrulaması değildir.

## Mevcut koddan doğrulanan eksik sınır

`native/include/harpq/cached_chunk_session.hpp` içindeki `Run` giriş/çıkışı host vektörüdür.
`native/src/cached_chunk_session.cpp` girdiyi H2D, sonucu D2H kopyalar; ayrıca her chunk'ta
sonluluk kontrolü için en fazla128 float D2H kopyası yapar. Yalnız Python sarmalayıcısı eklemek
aktivasyonları GPU'da tutmaz. Yeni sınır eski host arayüzünü bozmadan eklenmelidir.

Önerilen kabul sınırı: projeksiyonlar arasındaki aktivasyon payload'ı CPU'ya indirilmez;
sonluluk doğrulaması GPU'da yapılır, gerekiyorsa yalnız küçük durum/hata bilgisi host'a döner.
Token giriş/çıkışı ve kontrol metadatası aktivasyon payload'ından ayrı sayılır. CPU'nun I/O
ve çağrı sırasını yönetmesi, aktivasyonların CPU'da hesaplandığı anlamına gelmez. İlk doğruluk
diliminde senkron tamamlanma kullanılabilir; overlap veya hızlanma peşinen vaat edilmez.

## Korunacak sınırlar ve görünen maliyetler

- Dört sıralı2-bit aşama, prefix1–4, bütün-matris stage commit, eksik optional residual'da
  güvenli fallback ve bozuk base'de hata davranışı korunur. C2 S-grid/default değişikliği yok.
- SSD→registered RAM staging→GPU yolu ve açık RAM/GPU ağırlık-cache bütçeleri korunur.
  Yeni format, otomatik sınırsız cache veya tüm-model dense ağırlık kopyası yok.
- Mevcut reader açılışta zorunlu index/pack SHA doğrulaması yapar. Bu tarama bütün dosyaları
  okuyabilir; tüm ağırlıkları RAM/VRAM'de tutmak değildir. Başlangıç doğrulama trafiği ile
  demand inference trafiği ayrı ölçülür. “Hiç istenmeyen SSD byte'ına bile dokunmuyoruz”
  iddiası yapılmaz; doğrulama sessizce kaldırılmaz. Gerçek lazy açılış farklı bir sözleşmedir.
- TinyLlama'da embedding/norm/lm_head gibi dönüştürülmemiş ortak parametreler açıkça
  listelenip bütçelenir. Aktif KV GPU'da kalır; SSD'ye yazılmaz. Cache bütçesi toplam süreç
  RAM/VRAM bütçesi diye sunulmaz; aktivasyon, KV, workspace ve allocator farkı ayrıca raporlanır.
- İlk kapsam mevcut yerel TinyLlama, tek GPU, batch1 doğruluk pilotudur. Dense referans yalnız
  ayrı test yoludur; streaming çalışmasına gizli fallback değildir. Küçük katman/parite testi
  tam-model entegrasyon başarısı sayılmaz. Tam-model bağlantısına geçiş ayrı kabul kapısıdır.
- En az iki açık cache bütçesinde trafik ve bellek sayacı doğrulaması önerilir; tüm projeksiyon
  ağırlıklarının cache'lere aynı anda sığmaması gösterilir. Sonuçlar küçük modele ve gerçek
  ölçülen kapsama bağlı kalır; büyük model, hız üstünlüğü veya Q1/Pareto sonucu çıkarılmaz.
- Yeni model/veri/bağımlılık indirme, driver/toolkit güncelleme, MoE, quantizer ayar taraması,
  büyük PPL deneyi ve Git push/merge bu kapsamın otomatik parçası değildir.

## Salt okunur ortam kontrolü

2026-11-03, `ilkergalipatak@192.168.0.36`: RTX4090,24564MiB, sürücü580.178.04;
`nvidia-smi` compute listesi boş, mevcut pilot venv `pip check` başarılı.
`nvcc`12.0.140, G++12.4.0, CMake3.28.3; mevcut PyTorch2.7.1+cu126 ortamı değiştirilmedi.
Toolkit/PyTorch sürüm farkı, bağlayıcının ABI ve runtime kararında açıkça doğrulanmalıdır;
bir hata veya uyumluluk garantisi olarak varsayılmadı.

Bu turda yalnız inceleme ve ortam kontrolü yapıldı. Yeni CPU/CUDA/native test veya performans
koşusu yapılmadı. C2'nin geçmiş233 CPU ve üç CUDA testi yeni modüllerin doğrulaması değildir.
