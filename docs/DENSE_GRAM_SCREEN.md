# Yoğun Mistral-7B: aynı W4 baytlarıyla ikinci aşama yuvarlama deneyi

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
