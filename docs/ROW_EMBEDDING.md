# Mistral-7B: bütün girdi tablosu yerine gereken satırlar

**Ölçüm öncesi protokol.** Onarılmış gerçek W4 paketi, değişmeyen 32
katman / 224 projeksiyon ve ayrı 500 MiB FP32 çıktı başlığı. Girdi
tablosunun her satırı 4.096 FP32 (16 KiB). Mevcut safetensors dosyası
değişmez. Kaynağın tüm SHA-256'sı çevrimdışı doğrulanırken satır özetleri
üretilir; çalışma anında ~1 MiB'lık sabitlenmiş indeks okunur, yalnız istenen
satırlar konumundan okunup doğrulanır. Tek forward'da yinelenen ID diskten
bir kez istenir. Sıra ve tekrarlar korunarak pinned RAM'den GPU'ya geçer.
Bu giriş yolu tamponlu `pread` kullanır; projeksiyonların O_DIRECT
sayılarıyla uygulamanın istediği embedding baytlarını birbirine karıştırma.
Aktif hidden, attention ve KV GPU'dadır, yalnız token ID'leri seçime gelir.

Üç ayrı süreç: (A) tablo GPU'da ve GPU/RAM paket önbelleği 256/256 MiB,
(B) istenen satırlar ve aynı önbellek, (C) istenen satırlar ve 704/256 MiB
önbellek. C, serbest bırakılan 500 MiB'ın yalnız 448 MiB'ını kullanır;
tüm modeli saklamaz. RTX 4090 üzerinde her iş için 2 GiB host cgroup,
swap=0, ayrı 2.560 MiB MPS istemcisi, aynı soğuk özel model dosyaları,
ısınma yok. Önceki WikiText satır 31, 16 girdi (8+8), dört greedy çıktı.

19×32.000 logit A/B/C'de aynı olmalı; ayrıca SHA-sabit bağımsız yoğun
W4 skorlarında aynı argmax ve atol=rtol=.002 gerekli. B'nin PyTorch tahsis
zirvesi A'dan en az 490 MiB düşük; C'nin ilkinden sonraki her geçişte
hizalı projeksiyon okuması B'den en az 200 MiB düşük olmalı. Aynı dört
çıktı/aynı hassasiyet, OOM ve fallback yok. Açılış ve forward süreç blok
okumaları, PyTorch tahsisi ve native GPU cache ayrı raporlanır. Tek örnek,
zamanlama veya dil kalitesi üstünlüğü testi değil. Varsayılan yol değişmez.

### Kullanım

```sh
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
"$PY" -m harpq.embedding_rows "$ASSETS/full/shared/model.embed_tokens.weight.safetensors" "$NEW_INDEX"
"$PY" scripts/generate_packed.py --model mistral-repaired --assets "$ASSETS" --library "$LIB" \
  --embedding-row-index "$NEW_INDEX" --prefix 2 --cache-mib 704 256 --compact-ram --extent-reads \
  --trusted-demand-sha256 5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430 \
  --prompt 'The sky is' --max-new-tokens 4 --stream
```

İlk komut çevrimdışı bir kez çalışır, mevcut indeksi ezmez. Üretim komutu
bu kaynağa ait önceden doğrulanmış indeks SHA'sını bekler; yalnız adı
doğru diye bir indeks kabul edilmez. Tek istek/sabit prefix; embedding
okumaları ortak okuma bütçesine eklenmeden adaptif byte sınırıyla birlikte
açılmaz. İstek başına embedding okuması ve H2D ayrı sayaçlardır.
