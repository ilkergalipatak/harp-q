# Yoğun Mistral-7B: aynı W4 baytlarıyla ikinci aşama yuvarlama deneyi

**Karar: aday genel kapıyı geçmedi.** GPU 0'da özgün Mistral-7B-v0.1
referansı başarıyla tekrarlandı. Blok 0'daki grup-kovaryans yuvarlaması
iki panelde de eski HARP-Q'dan daha düşük projeksiyon hatası verdi, ancak
tam dosya boyu eşitliği sağlanmadı ve statik RTN daha doğru kaldı.
Varsayılan kuantizer/format değişmedi. Aşağıdaki kayıt önceden
sabitlenen karar ile sonradan yapılan teşhisi birbirinden ayırır.

**Gerekçe (arşiv, yeni GPU sonucu değil).** [4.096 hedefin](MISTRAL_MLP_CONFIRM.md)
SHA-doğrulanmış 64 pencere kaybında, gerçek etiketleri gören bir seçiciye
her pencere için iki mevcut MLP politikasından iyisini verdik. NLL için
`mean(min(standard, down)) = 3,09803`, Q4_K_M = 2,93072; fark +0,16732
nat/hedef [%95: +0,14300; +0,19285]. İdeal seçici 64 pencerenin yalnız
2'sinde Q4_K_M'den iyi. Her pencere 64 hedef, 32 komşu pencere çifti birlikte
örneklendi (10.000 çekiliş, PCG64 620297). Kaynak: `build/mistral-mlp-confirm-x9piwh-scores.json`,
SHA-256 `c159ef7df74ec8db5779350ec068570096dd95a7f7b2003e8f35ea8276c7dd86`.
Bu, **iki kaydedilmiş politika arasında pencere başına tek seçim** için bir
sınır; token/katman seçimleri veya yeni temsiller hakkında imkânsızlık ispatı değil.

## Model sonuçlarını açmadan sınanacak tek aday

1. WSL GPU 0; Mistral-7B-v0.1 revizyonu ve iki shard SHA-256'sı
   `src/harpq/mistral_spec.py` içindeki pinlerle eşleşmeli. Deney yalnız
   blok 0 Q/K/V içerir. Referans: gerçek embedding, ilk RMSNorm (eps 1e−5),
   özgün projeksiyonlar, FP32/TF32 kapalı. Q/K çıktıları rotary öncesi.
2. Kontrol `balanced_w4`. Aynı base kodları, iki FP16 ölçeği, grup128 ve
   aynı paket boyutu. Başlangıç kontrolün ikinci aşama kodları. Her 128'li
   girdi grubu için kalibrasyon aktivasyonlarından merkezlenmemiş
   `G=XᵀX/N + 0,02*mean(diag(XᵀX/N))*I`. Artan sütun sırasında bir
   tarama; diğer kodlar sabitken `eᵀGe`'yi en küçülten yasal ikinci kod.
   Eşitlikte mevcut kodu koru. Eski W6/W8 suffix'i kullanma. Yeni bir GPTQ
   iddiası değil; yöntem varsayılan çalışma yolunu değiştirmez.
3. Kalibrasyon: [3,32000) kimliklerinden, iki ölçüm panelinin içerdiği
   kimlikleri dışla; PCG64 620298 ile tekrar etmeden 4.096 kimlik seç.
   Bunlar doğal metin frekansı olarak sunulmaz. Değerlendirme için mevcut
   WikiText panelleri: 64×65 (`8b24d039a9a6a473d0a0fc17f9111ea337e32d21525ba2d1d49357f38667fa95`)
   ve 24×38 (`e2cc815e74dba3c5a2e4182827e15721830e06da1ead7d4e7f5e50efcc09c859`).
   Bunlar araştırmada daha önce görülmüş, bu adayın uydurulmasında
   kullanılmayan girdiler. İlk projeksiyon girdisi kelime kimliğine bağlı
   olduğundan kalibrasyonla ortak kimlik olmasın. Tokenizer değiştirilmez.
4. Her panel/matris için pencere başına ortalama karesel çıktı hatası (MSE)
   ölç. Üç matrisi eşit ağırlıklandır: her birinin ortalama MSE oranlarının
   aritmetik ortalaması. **Her iki panelde** ortalama oran ≤0,90 ve tek tek
   her oran ≤1,00 olmalı. Her iki panelde aynı pencereleri her üç matris ve
   kolda birlikte örnekleyen %95 bootstrap aralığının üst ucu <1,00
   (10.000, PCG64 620299). W2 bitleri, ölçekler ve paket boyutları birebir
   aynı olmalı. Etiket veya dil kaybı değildir. Yalnız geçerse daha derin
   katmanlar ve tüm model NLL karşılaştırmasına kaynak ayır. Geçmezse
   bu adayı bu panelde yeniden ayarlama; sonucu sakla.

**Ayrı taşınabilirlik kontrolü:** Taramanın sayısal kararı ne olursa olsun,
geçerli iki shard ile kaynak modeli WSL'de arşivlenmiş 64×64 gerçek hedefe
uygula. Tüm 32 katman/224 projeksiyon, özgün ağırlıklar ile TF32 kapalı FP32
hesap; yalnız bir yoğun projeksiyon GPU'da, ortak başlık/embedding ayrı.
64 pencerenin her birinin NLL değeri eski Ubuntu kaydına 0,0002 nat içinde
gelmeli. Bu önceden kullanılmış panelde yalnız referans ortamı doğrulanır:
yeni adayın tam model kalitesi, native HARP-Q hız/bellek testi değildir.

**İkincil referans, aday sonuçları açılmadan:** mevcut
`harpq.model_pilot.rtn4` (grup128, simetrik −7…7, FP16 ölçek) ile aynı
özgün Q/K/V ve aynı iki aktivasyon paneli. Gerçek diskte paketli RTN
çalıştırılmadığı için yalnız projeksiyon MSE'si ve teorik payload bildirilir.
Bu GPTQ, Q4_K_M, tam-model dil kalitesi veya aynı-baytlı sistem karşılaştırması
değildir. RTN ne yönde çıkarsa çıksın birincil kapı aynı kalır.

## Son hedefin kanıtı

Bir Q/K/V taramasının geçmesi yeterli değildir. Yeni metinle tam Mistral
kalitesi, dış kontrolle karşılaştırılabilir iki bütçede gerçek talebe bağlı
SSD→RAM→GPU üretimi ve belirsizlik ölçülecek. Dil kalitesi ve gecikme için
eşikler bu deneylerden önce dondurulacak. Başarı yayımlanabilir sistem
iddiası için ayrıca farklı bir klasik yoğun Transformer ve güncel bir MoE'de
doğrulanmalı. İkinci donanımda da doğrulama olmadan genelleme yapılmaz.

## Çevrimdışı çalıştırma

WSL kanıt kökünde `r=/home/ps-a/harpq-wsl-preflight.LPsJWC`,
`s="$r/dense-mistral-goal.4mPGTo"` ve `py="$r/model-venv/bin/python"`.
Fiziksel GPU 0'ın tam UUID'si ile CUDA maskesi, `PYTHONPATH=src:scripts`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib"`,
WSL ext4 geçici dizini, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=2`;
model ve veri erişimi yerel. Aşağıdaki yollar **yeni** sonuç hedefleri olmalı.

```sh
cd "$s/code"  # 6baddcb
"$py" scripts/screen_mistral_gram.py "$s/model" "$r/assets/inputs/ids.npy" \
  "$r/e6-replica.c36EIM/panel/ids.npy" "$r/e6-clock.lqHZpI/libharpq_clock.so" "$s/repeat-screen"
cd "$s/original-src"  # 708fa30
"$py" scripts/replay_mistral_original_wsl.py "$s/model" "$r/assets/inputs/ids.npy" \
  "$s/mistral-mlp-confirm-x9piwh-scores.json" "$s/repeat-original.json"
```

## RTX 4090 sonucu ve bağımsız denetim

Orijinal iki shard toplam 14.483.498.040 B; tam dosya SHA-256'ları kayıtlı
revizyonla eşleşti. 64×64 hedefte 32 katman/224 projeksiyon, FP32, TF32
kapalı. Referans aynı anda bir yoğun projeksiyon için 224 MiB GPU tamponu
kullandı (toplam süreç VRAM'i değil). NLL **2,916952420375229**, PPL
**18,4848674**. Ubuntu arşivinden en büyük pencere NLL farkı 2,49e−14
nat/token. Bu özgün checkpoint sonucudur, adayın tam model kalitesi değil.

| Oran (düşük daha iyi) | 64×65 konum | 24×38 konum |
|---|---:|---:|
| Aday / dengelenmiş HARP W4, Q MSE | 0,7427 | 0,7742 |
| Aday / dengelenmiş HARP W4, K MSE | 0,7687 | 0,7994 |
| Aday / dengelenmiş HARP W4, V MSE | 0,9267 | 0,9626 |
| Üç oranın ortalaması [%95] | 0,8127 [0,8014; 0,8253] | 0,8454 [0,8217; 0,8729] |
| Aday / statik RTN-W4, Q MSE | 36,74 | 37,08 |
| Aday / statik RTN-W4, K MSE | 38,94 | 39,40 |
| Aday / statik RTN-W4, V MSE | 1,42 | 1,46 |

RTN kalite farkı bir hız/bellek iddiası değil. Üç projeksiyon da gerçek
RMSNorm çıktılarında hesaplandı; eğitimli tüm modelin logitleriyle
karıştırılmamalı. Testin iki paneli de bu araştırmada daha önce kullanıldı.

**Boyut ve SSD kontrolü:** Her iki yerleşimde W4 için tek-vektör native
tanıkta Q 9.175.040 B SSD, 8.914.176 B H2D; K ve V ayrı ayrı
2.293.760 B SSD, 2.228.544 B H2D. Sıfır GPU/RAM ağırlık cache'i,
aktivasyonlar GPU'da. Depolanan base/ikinci aşama pack boyları birebir
eşit. Ama `index.bin` aday−kontrol farkı **Q +2 B, K +1 B, V −1 B**;
toplama bakarak veya indeksleri dışarıda bırakarak önceden konmuş tam
eşitlik şartı geçirilmedi. Q'nun 32 indeks kaydında yalnız ondalık
CRC32C değişti; yazılan rakam sayılarının toplamı farkı açıklıyor.

İlk çalıştırma (`run1`) Q için bu farkta durdu. Dosyalar ve hata günlüğü
saklandı. `f0e8b93` aynı adayı, ölçekleri, veriyi ve karar eşiğini korudu:
dosya boyu ihlalini sonuçta **başarısız** olarak kaydedip diğer matrisleri
ölçtü. Tamamlanan koşu `run2`; iki koşunun Q base/refine/manifest/indeks
dosyaları mod başına byte düzeyinde aynı. CPU ispatı altı gerçek W4
container'ını tekrar açtı; W2 kodları ve ölçekleri eşleşti. Çıktıların
farkı yerine doğrudan ağırlık hatasını projekte ederek **528** pencere
MSE'sini doğruladı (en büyük göreli fark 7,54e−7'den küçük).

WSL2 Ubuntu 26.04, ext4, Linux 6.6.87.2, RTX 4090 GPU 0, sürücü
610.88, PyTorch 2.7.1+cu126. Isınma/latency benchmarkı yok.
Makinede cgroup RAM için 2/4 GiB, swap=0 doğrulandı; yerel Linux'taki
GPU/MPS kota aracı bilinen yollar/PATH üzerinde bulunmadı. Bu çalışmadan
eş VRAM'de rakip hızlanması çıkarılmaz.

Küçük kanıt kopyası: `build/dense-mistral-goal-4mPGTo/`. SHA-256:

- `original.json`: `2f913dddad78bc0f84e851d93504576c9d371d4aaf103ab4115758b3e2238c5d`
- `run2/result.json`: `412722d975fdff9a08586855655128c19ce03659f852b523a29e5035b4c93c5a`
- `audit.json`: `f398f5e4293a6ca4a5d246bdd6b0dd121b2076fb43f7a5270763980b286e4327`
- `rtn.json`: `ce5bf7fbf5239bb9d2d178610f66f7c45362136df7d862ec1491096cd2448396`

Tam rapor için yukarıdaki ilk komutu `$s/complete-src` (`f0e8b93`)
içinden çalıştır. Aynı checkout'ta CPU ispatı:

```sh
"$py" scripts/audit_mistral_gram_wsl.py "$s/model" "$s/run2" "$r/assets/inputs/ids.npy" \
  "$r/e6-replica.c36EIM/panel/ids.npy" "$s/repeat-proof.json"
"$py" scripts/mistral_gram_rtn_context.py "$s/model" "$s/run2" "$s/repeat-proof.json" \
  "$r/assets/inputs/ids.npy" "$r/e6-replica.c36EIM/panel/ids.npy" "$s/repeat-rtn.json"
```

**Sonraki karar:** Bu yuvarlamayı aynı panelde yeniden ayarlama veya W4
uygulamasını tüm 224 matrise yayma. Yoğun Mistral'da önce **ayrı bir temsil**
ile W4'te statik RTN değerlerini gerçekten geri kurabilecek iki sıralı
2-bit paket mümkün mü sınanmalı. W2 tek başına yürümeli; varsa base
ofseti, metadata, hizalama, ek hesap ve H2D gizlenmemeli. v2 anlamını
sessizce değiştirme. Matematiksel eşlik geçse bile PPL ve eş bütçeli
tam-model sistem kapıları açık kalır.
