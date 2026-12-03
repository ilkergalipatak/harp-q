# Korumalı Mistral bütçesi: kaynak ayrımı ve RTX 4090 referans kontrolü

**3 Aralık 2026.** Yeni 16 belgeyle ölçüm henüz yapılmadı. [Ön kaydın](MISTRAL_PROTECTED_RATE_PROTOCOL.md) istediği seçici, 84 çift-katman ve 133 tek-katman paketiyle çalışıyor. Eski BF16 referans girdilerini WSL2, RTX 4090 GPU 0 üzerinde 32/32 katmanda bit düzeyinde yeniden ürettik. Bu, ölçme düzeneğinin doğrulanmasıdır; korumalı seçicinin iyileşme gösterdiği anlamına gelmez.

## Aynı metni ikinci kez “yeni” diye ölçmemek

Kaynak birimi pencere değil **makale**. WikiText-2 raw eğitim dosyasının 36.718 satırında 600 üst düzey makale bulundu. İki eski token penceresi örtüşmese bile aynı makaleye dokunuyorsa o makalenin tamamı elendi. Tokenizer değiştirilince sayılar değişiyor: 2.811.494 Mistral tokenı ile 2.874.558 TinyLlama tokenını aynı indeks uzayında karşılaştırmadık.

| Denetim | Kanıt | Sonuç |
|---|---|---|
| Mistral'ın yakın dönem eğitim panelleri | 18 mühür, 20 girdi dosyası, 944 pencere. Her dizinin kaynak konumu yeniden tokenlaştırılan eğitim metniyle aynı. G03/G09'un 32×64 girdisi kapsama ayrıca bağlandı. | 422 makale elendi; **en fazla 178** kaldı. |
| Granite'in önceki eğitim girdileri | Granite tokenizerıyla 2.991.040 ID; 5 panel, 176 pencere, ilgili iki panelde önceki 8 kaynak tokenı da dahil. Ham metindeki makale başlangıçlarına geri eşlendi. | Bu aile tek başına 153 makaleye dokunmuştu. Aileler arası örtüşme var; sayılar toplanmaz. |
| TinyLlama kalibrasyonu ve kontrolü | WSL'deki sıfır ağırlık tensörlü sözlükle kaynak baytları yeniden oluşturuldu. Üç adet 65.536 tokenlık kalibrasyon dizisinin ve ayrı 32.768 tokenlık kontrol dizisinin SHA-256'sı Mac arşiviyle eşleşti. İlk dört kalibrasyon bloğu da dışlandı. | Bu kapsam 286 makaleye dokunuyor; Granite ve yakın dönem Mistral ile birlikte **99** kaldı. |
| Erken Mistral çalışmaları | Karma bit, blok etkileşimi, sinyal ve KV çalışmasındaki özgün pencereler; iki eğitim isteği dahil 138 eğitim aralığı. Tam eski KV protokolünün SHA-256'sı bağımsız tekrar üretildi. | Birleşimde **94** eğitim makalesi kaldı; 94'ü de en az 64 token. |
| Kör tekrar kontrolü | Ön kayıtlı sıralamadan çıkan ilk 16 adayın 64 tokenı, hem tek makale hem birleşik kaynak biçiminde karşılaştırıldı. Eğitim dosyasında başka makale, arşivli WikiText test, Shakespeare veya daha önce kullanılmış 64 İngilizce ekranlama örneğinde birebir tekrar yok. | **Kısmi ön kontrol.** Eski WikiText validation kopyası henüz kontrol edilmedi. Adayların kimlikleri dışarı verilmedi; disk üzerinde yeni panel mührü/ID dosyası oluşturulmadı. Kapalı WMT rezervi açılmadı. |

Eksik dosya yeni değerlendirme verisi değil: [önceki Mistral çalışmasında kullanılan](MISTRAL_HELDOUT_QUALITY.md) sabit WikiText validation kopyası. SHA-256: `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`. Eşit bir kopya bulunur veya geri alınmasına izin verilirse **yalnız çakışma sorgusunda** kullanılır; seçilecek metinler daima eğitim dosyasındandır. Çakışma çıkarsa alternatif 17. makaleyi almak yok: deney durur. Hiç çıkmazsa aynı sıralamanın 16 girdisi mühürlenir. Bu prosedür çalışma panelleri arasında ayrım sağlar; modelin ön eğitiminde bu metni hiç görmediği iddiası değildir.

## GPU ve seçim kontrolleri

**G20 sırasında yerel kopya denetimi:** [Sabit Hugging Face revizyonundaki dosya listesi](https://huggingface.co/api/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) aynı LFS SHA-256'yı ve **657.209 B** boyutu doğruladı; parquet gövdesi indirilmedi. Mac proje arşivlerinin 817'sinde üye adı ne olursa olsun bu boyutta dosya yok; build'deki bağımsız dosyalar, yerel Git nesneleri, WSL deney alanı (ilgisiz kısıtlı derleyici klasörü hariç) ve bilinen HF önbellekleri de eşleşme üretmedi. Dizinlerin bulunmaması başka bir makinede veya yedekte kopya bulunmadığını kanıtlamaz. Yeni bir veri seti, yeni model veya shard gerekmiyor; tam kimlikli eski kopya yalnız karşılaştırma için gerekli.

Sabit Mistral-7B-v0.1'in iki özgün shard'ı ve yapılandırma SHA'ları doğrulandı. Eski 32×64 token bütünüyle aynı sırada işlendi. 32 katmanın her birinde MLP'ye giren BF16 tensörünün (32×64×4.096) SHA'sı önceden kaydedilmiş bağımsız değerle aynıydı. Logit veya yeni dil kaybı hesaplanmadı. PyTorch 2.7.1+cu126 / CUDA 12.6, deterministik eager hesap, TF32 kapalı, 4 GiB no-swap host cgroup; GPU ayırıcısının ayrılmış bellek zirvesi 14.738.784.256 B. Burada orijinal BF16 öğretmen kullanıldı; bu zirve **HARP-Q paket okuyucusunun bellek tüketimi değil**.

G03'ün yalnız ilk 1.024 fit konumundan iki 32×14 ortalama, fiyatlar ve 217 grupluk sabit kontrol yeniden üretildi. Tam paket bütçesi: 84×987.136 + 133×1.101.824 = **229.462.016 marjinal B/token**. [Seçicinin bir adımı](../src/harpq/protected_rate.py) yalnız güncel düşük ürün sinyali, aynı ailenin ilerideki katmanlarının **fit ortalamaları** ve kalan hakkı kabul eder. Referans testleri, ileri bir gözlemin geçmişi değiştirmediğini, bütçenin iki aile arasında taşınmadığını ve toplam kazanç olumlu olsa bile kötüleşen ailenin kabulü engellediğini kontrol eder.

## Tekrar

WSL deney kökünde `protected-rate.ssFVOD` içinden [26 küçük SHA-256 kaydını](evidence/mistral-protected-rate-preflight.sha256) `sha256sum -c <liste>` ile doğrula. Kapsam JSON'ları, eski kaynak protokolleri ve fit dizileri bu dizindedir; ağırlık, ham metin, aday kimliği ve tam aktivasyonlar Git'te değildir.

- [Yakın Mistral](../scripts/audit_protected_train.py), [erken Mistral](../scripts/audit_protected_early.py), [Granite](../scripts/audit_protected_granite.py) ve [TinyLlama](../scripts/audit_protected_legacy.py) denetimlerinin çıktıları yeni seçimin sabit girdileridir. TinyLlama için [sözlük aracı](../scripts/protected_vocab_offsets.cpp) mevcut llama.cpp başlık/kütüphanesiyle derlenir; model indirmez.
- `protected-rate.ssFVOD/draw.t2rlNB` içinden, mevcut deney Python'uyla `PYTHONPATH="$PWD:$PWD/.." ../../model-venv/bin/python normalized-input/freeze_protected_documents.py ..` kör ön kontrolü yapar. Nihai adım için aynı komuta `--validation <doğrulanmış-eski-dosya> --out <henüz-olmayan-panel-dizini>` eklenir. Yanlış hash veya var olan çıktı kabul edilmez. İlk başlatıcının göreli yol hatası skorlamadan önce durdu; onarım ayrı dizindedir.
- [Kalibrasyon dışa aktarımı](../scripts/launch_protected_fit.sh) veri dizinini oluşturduğu için temiz hedef ister. İlk denemede eski modülün beklediği ortam değişkeni tanımlı değildi; hiçbir fit dosyası oluşmadan durdu. Başarılı sürüm ve fit makbuzu `draw.t2rlNB/normalized-input/fit/fit.json` ile ilişkilidir.
- [GPU tanığı](../scripts/replay_protected_teacher.py) yalnız eski paneli açar. Deneyin mevcut kaynak ve Python yolları, aynı fiziksel GPU UUID'si ve `CUBLAS_WORKSPACE_CONFIG=:4096:8` ile `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 -- <python> replay_protected_teacher.py <WSL-deney-kökü>` olarak tekrarlanabilir.

**Sonraki karar:** son tekrar kontrolü → panel mührü → yeni belgelerde BF16 katman girdileri → düşük sinyalle maskeleri mühürle → ayrı süreçte gerçek yerel hatayı aç. [G11 eşikleri](MISTRAL_PROTECTED_RATE_PROTOCOL.md) değişmedi. Bu aşamada yeni PPL, hız veya mimariler arası üstünlük sonucu yok.
