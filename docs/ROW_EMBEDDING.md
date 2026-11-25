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

## RTX 4090 sonucu

Ubuntu 24.04, sürücü 580.178.04, CUDA 12.0 / SM89 / G++12, Samsung 980 PRO
ext4. Soğuk ilk geçişte üç kol da 3.795.845.120 B projeksiyon paketi okudu:
henüz paket cache'i dolu değildi. Sonraki dört geçişin **her birinde**:

| Yerleşim | Açılış süreç blok okuması | Sıcak projeksiyon okuması | Sıcak projeksiyon H2D | PyTorch GPU tahsis zirvesi |
|---|---:|---:|---:|---:|
| A: yerleşik tablo | 1.076.781.056 B | 3.254.968.320 B | 3.440.828.416 B | 1.093.732.864 B |
| B: satır yükle | 553.517.056 B | 3.254.968.320 B | 3.440.828.416 B | 569.444.864 B |
| C: satır + büyük GPU paket cache'i | 553.517.056 B | 2.906.316.800 B | 3.102.102.528 B | 569.444.864 B |

Sadece girdi tablosunu kaldırmak sıcak projeksiyon trafiğini değiştirmedi.
Alan paketlere verilince geçiş başına **348.651.520 B (%10,71)** daha az
hizalı okuma ve 338.725.888 B daha az projeksiyon H2D gerçekleşti.
Prompt'u dahil edip dört çıktı tokenına bölersek projeksiyon okuması
4.203.929.600 → 3.855.278.080 B/token (%8,29 düşüş).
Satır kollarında girdi ağırlığı için beş geçişte toplam 311.296 B istendi
ve GPU'ya gitti. A'da açılışta 524.288.000 B GPU'ya gitti. Bunlar
uygulama baytlarıdır; süreç blok sayacı ayrıca OS sayfa okumalarını içerir.
Native GPU cache rezervasyonu A/B'de 268.435.456, C'de 738.197.504 B;
tablodaki PyTorch zirvesi bunu içermez. Son KV üç kolda da 4.980.736 B.

Üçünde de dört ID `[4713,23843,28723,13]`. Tüm 19×32.000 FP32 skor
**birbirine birebir eşit**; bağımsız kuantize yoğun W4 referansına göre
maksimum mutlak fark 0,00005675, 19/19 argmax aynı. Üst sınırlar ve önceden
belirlenen iki kazanım eşiği geçti. İlk denetim referansın batch eksenini
token ekseni olarak dilimlediği için başarısız oldu. Özgün koşular saklandı;
aynı referans SHA'sı, aynı tolerans ve aynı ham matrisler doğru
`[0, :19]` dilimiyle tekrar denetlendi. Üstün hız ya da genel kalite
sonucu çıkarılmadı.

Ubuntu: `/home/ilkergalipatak/harpq-row-input.wKQkSs`. Çalıştırma
`ed75e55`, denetim düzeltmesi `5423204`, kullanıcı komutu `dfc5ef3`.
`pilot/audit.json` SHA-256: `f4fcb10112524d9834df38ca0c640377d5209af0120b4a76bdaeba8da5321b0f`.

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
doğru diye bir indeks kabul edilmez. Bu ilk deney tek istek/sabit prefix
ve tamponlu okuma yoludur. Daha sonra eklenen [ortak hizalı okuma
bütçesi](JOINT_ROW_BUDGET.md) tek istekte adaptif prefix ile doğrudan
okumayı destekler. İstek başına embedding okuması ve H2D ayrı sayaçlardır.

**Komutun ayrı RTX kontrolü:** “The sky is” ile W2/W4/W6/W8'in her birinde
yerleşik ve satır yüklemeli komut aynı canlı token dizisini ve aynı
projeksiyon sayaçlarını verdi (sekiz bağımsız süreç; bunlar cgroup
gecikme ölçümü değil). W4'te dört çıktı `[272,3607,354,272]` ve toplam
114.688 B embedding; diğer prefix'lerde iki çıktı ve 81.920 B. Hatalı
indeks özetiyle hiçbir token yayımlanmadı. CPU tekrar denetimi:

```sh
"$PY" scripts/check_embedding_cli.py "$STUDY" "$NEW_REPORT"
```

Denetim kaynağı `999a46e`; Ubuntu `cli-audit.json` SHA-256
`9e52f7830df6b6d33657218c8e6d879b102a00905c34954f94539d122dca76d2`.
Mac ve Ubuntu'da 454 Python testi, smoke ve iki golden kontrolü geçti.
