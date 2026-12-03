# Mistral: talep edilen kuantize bitleri açmanın bedeli

## G26 — bir gerçek decode adımının profili

[G23'te](MISTRAL_LIVE_EXTENTS.md) tekil gate/up sistem çağrıları toplam sürenin %0,84'ünden azdı. Kalan süreyi varsayımla GPU'ya veya SSD'ye yüklemiyoruz. Mühürlü G23 tekil okuyucu, aynı prompt ve aynı 4 GiB host/GPU sınırları ile çalışır. Dört prompt konumu normal; yalnız sıfır tabanlı konum 4, yani modelin ürettiği ilk tokenın ilk geri beslenişi, profillenir. Son iki konum yine normaldir. Bu bir performans karşılaştırması veya dil kalitesi örneklemi değildir.

Her sarmalanmış çağrının duvar süresinden iç içe çağrıların **bütün** süresi düşülür; toplam, profillenen adımı verir. İkinci görünüm cProfile'ın ana iş parçacığındaki kendi/cumulative süreleridir; bunlar ilk görünüme eklenmez. CUDA çağrıları bilinçli olarak evreler arasında ayrıca senkronize edilmez: gösterilen, CPU'nun ilgili çağrıda geçirdiği başlatma, hesap veya bekleme süresidir, cihaz üzerindeki kesin kernel süresi değil. Son logit/KV doğrulaması profil adımına dahildir. Token, tüm sayısal tanıklar, ücretli çerçeveler ve H2D gövdeleri G21 ile aynı olmadıkça profil kabul edilmez.

## G27 için ön karar — daha az CPU işi karşılığında daha fazla dosya baytı

**Yalnız** G26'da ebeveyn ve orta paketlerin açılması birlikte adım süresinin en az %40'ı çıkarsa şu pilotu aç: Aynı paketlerin aynı kuantize bitlerini, ikincil entropi kodlaması olmadan HQGT001'in var olan literal modunda sakla. BF16 model yüklemek, açılmış FP32 matrisleri saklamak veya önceden doğru cevabı vermek yok. Yalnız grupla birlikte istenen önekler okunur; her çerçevede boyut, SHA ve önceki çerçeve bağı korunur. Tam sıkıştırılmış kontrol aynı rANS tel biçimindeki [önceden doğrulanmış C++ tablo çözücüsünü](MISTRAL_ONLINE_LOOKUP_REPLAY_PROTOCOL.md) kullanır; daha yavaş skaler G23 karşısında tek başına kazanç yeterli değildir.

Test öncesi sabitler: literal split bankası indeks dahil **1.898.389.504 B** (kodlanmış 1.780.891.648 B); sıcak tam geçiş **2.255.925.248 B** (kodlanmış 2.139.918.336 B). Ortak ağırlık, kota ve H2D aynı; aynı SSD veya tam-model yerleşik bayt iddiası yok. Ek bankayı WSL'de yeni, özel dizine toplam 2 GiB sınırıyla hazırla; ağırlık indirme ve mevcut banka üzerine yazma yok. Builder zamanını inference'a karıştırma.

Sıra **LUT, literal, literal, LUT**; dört ayrı süreç, tek GPU 0, batch 1, dört prompt + üç geri besleme, her zamanki boş başlangıç cache'i. Birinci ve ters sıra çiftlerinin her birinde üç gerçek decode adımının medyanı ≥%20 düşmeli; sıcak dosya cezası ≤%6, gate/up bankası disk cezası ≤%8. Her çıkışın, maskenin ve izin verilen paket sırasının G21 karşılığıyla eşliği zorunlu; gerçek okunan ofset/boyutlar kendi indeksinden yeniden hesaplanmalı. Olumlu sonuç sadece bu iki HARP-Q temsilinin bu istekteki ödünleşmesidir; harici çıkarım motoruna üstünlük veya G11 kalite kararı değildir.

## G26 sonucu: zaman nerede geçti?

İlk profilde okuma gözlemcisi, önceden bağlanmış geri çağrıyı kaçırdı: paketlerin kendisi okundu fakat bu süre yanlış evreye yazıldı. Bu koşunun evre tablosu reddedildi. Kapsam sayacı düzeltilip test edildikten sonra **tüm istek** yeni süreçte tekrarlandı; birinci koşudan süre taşınmadı. Aşağıdaki sonuç düzeltilmiş koşunun tek profilli adımıdır. Her iki makinedeki denetçi, yedi geçişi G21’in sayısal tanığı ve ödenen çerçeveleriyle karşılaştırıp aynı kabul kaydını üretti ([SHA-256 listesi](evidence/mistral-decode-profile.sha256)).

| Ayrık duvar süresi | Çağrı | Saniye |
|---|---:|---:|
| Taban paketini açma | 448 | 33,200 |
| Orta paketi açma | 357 | 16,363 |
| Gate/up dosya okuma ve host kopyası (indeks dahil) | 890 | 0,561 |
| Diğer bütün evreler (ortak ağırlıklar, cihaz işlemleri, doğrulama vb.) | — | 7,312 |
| **Doğrulanmış adım** | **1** | **57,436** |

İki paketi açmak **%86,29**: önceden koyulan %40 eşiği geçildi. Ayrı işlev profilinde 12.880 `Rans.decode` çağrısının kendi süresi 36,651 s, NumPy `reshape` çağrılarınınki 5,736 s. İlki yabancı işlev çağrılarındaki süreyi de içerir; saf C çekirdeğinin süresi değildir. Bu sayılar tabloya **eklenmez**. Sonuç, G23’te neden sadece sistem çağrılarını azaltmanın yetmediğini açıklıyor; her cihazda disk önemsizdir demiyor.

## Tekrar ve bağımsız denetim

[G21 ortamı](MISTRAL_PROTECTED_GENERATION.md): WSL2/ext4, tek RTX 4090 GPU 0, sürücü 610.88, CUDA 12.6, PyTorch 2.7.1+cu126, deterministik FP32/TF32 kapalı. G23'ün fiziksel split bankasında ve aynı yerel model ortamında çalışılır. Aşağıdaki ilk iki komut GPU'da; değişkenler mühürlü deney dizinleridir. Her başlatıcı ve yardımcıları kendi **yeni, özel, boş** çıktı dizininde bulunmalıdır. G26 için `profile_decode_step.py`; G27 için `build_literal_transport.py`, `literal_transport.py`, `run_decode_codec.py` ve `replay_online_lookup.py` başlatıcının yanındadır. G27 ayrıca önceki deneyin hash'i doğrulanan `online-lease.5elRAF/rans-pair.so` ve `rans-report.json` dosyalarını kullanır. Yerel önkoşullar yoksa deney durur; indirme yoktur.

```sh
bash "$G26/launch_decode_profile.sh" "$G23" "$G21" "$G19" "$FITDIR"
# G26'nın bağımsız denetimi admit_literal=true döndükten sonra:
bash "$G27/launch_decode_codec.sh" "$G23" "$G21" "$G19" "$FITDIR"
```

Repo kökünden yalnız küçük sonuç dosyalarıyla (GPU veya model gerekmez):

```sh
PYTHONPATH=src python scripts/audit_decode_profile.py "$G26" "$G21"
PYTHONPATH=src python scripts/audit_decode_codec.py "$G27" "$G21" "$BUILDER_SHA256"
```

G26 için dört dosya yeterli: `receipt.sha256`, `profile.json`, `split.json`, `split-trace.json`. G27 için `builder.json`, kendi `banks.json` ve `index.bin` dosyaları, dört koşunun üç JSON'u ve makbuzu gerekir. Her ikisi de G21'in bağımsız `split.json` ve `split-trace.json` tanıklarına bağlanır. Ortak uyumluluk metadatasındaki eski disk planı literal yerleşimin ölçülen boyutu değildir; yeni indeks ve dosya tahsisi ayrı sayılır.
