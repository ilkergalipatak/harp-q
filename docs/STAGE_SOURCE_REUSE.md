# Aynı pack için I/O kaynağını her pakette yeniden açmamak

**Karar:** `--reuse-stage-source` isteğe bağlı olarak tutuldu. [Önceden
belirlenen kabul eşiği](MISTRAL_DECODE_PHASES.md) iki ayrı ölçüm çiftinde
de geçildi: Mistral-7B-v0.1 W6 sıcak decode medyanı %13,89 ve %13,97
azaldı. Bu, aynı paketleri daha az dosya/kuyruk kurulumuyla okuma kazancı;
daha az SSD okuma, farklı precision veya daha iyi dil kalitesi değil.

**Mekanizma.** V2 okuyucusu her aşamanın tek bir pack'e ait olduğunu
indeksi kabul etmeden doğrular. İlk SSD ihtiyacında normal şekilde doğrulanmış
dosya açılır ve bir `io_uring` oluşturulur. Sonraki istek aynı aşamadaysa
kimlik denetiminden sonra mevcut kaynak kullanılır. Her istek yine ayrı
gönderilir, tamamlanması beklenir ve CRC/codec'ten geçer. Tamamen cache'te
bulunan aşama dosya açmaz. Aşama/matris bitişinde, eksik/bozuk residual'da
ve istisnada kaynak kapanır. Eşzamanlı prefetch, bütün katmanı okuma,
ek pinned slot veya SSD'ye KV yazma yok. Varsayılan, paket başına yaşam
süresidir; eski çağrı biçimleri ve disk formatı değişmedi.

## RTX 4090: aynı kitaplık, ters sıralı iki çift

[Donanım ve sabit kaynaklar](CONSTRAINED_W6.md): Ubuntu 24.04.4, Ryzen
7950X, RTX 4090, 580.178.04, CUDA toolkit 12.0.140, Torch 2.7.1+cu126,
GCC 12.4, Samsung 980 PRO/ext4. Tanılamasız Release derleme, batch=1,
16 sabit girdi (8+8 prefill), dört greedy token, ısınma yok. Her süreç
başında özel model dosyaları soğuk; 4 GiB cgroup, swap=0, 2.560 MiB
CUDA istemci tavanı. İki kolda da aynı kompakt GPU/RAM paket bütçesi:
256/1.280 MiB. Aynı .so kullanılarak yalnız kaynak ömrü değiştirildi.

| Koşu (sırasıyla) | Açılış dahil ilk token (s) | Üç sıcak decode adımı (s) | Direct kaynak açılışı / sıcak token |
|---|---:|---|---:|
| Paket A | 46,669 | 5,836 / 5,832 / 5,809 | 25.311 |
| Aşama A | 44,736 | 5,025 / 5,021 / 5,022 | 484 |
| Aşama B | 44,707 | 5,034 / 5,033 / 5,032 | 484 |
| Paket B | 46,720 | 5,861 / 5,851 / 5,832 | 25.311 |

Soğuk ilk geçişte 35.328 → 672 kaynak açılışı. Sıcakta **25.311 okuma**
yine ayrı ayrı yapıldı; yalnız kaynak açılışı **484** oldu. Her çiftte
üç sıcak adımın medyanını kıyasladık; bunlar servis p50/p95'i değil.
Tüm adımlarda manifest hesabı, gerçek açılış sayacı, RAM/GPU isabetleri
ve beklenen baytlar uyuştu. Her sıcak adımda Linux blok okuması =
native direct okuma = **4.048.015.360 B**; ağırlık H2D **5.294.946.304 B**.
Bütün koşular aynı dört ID ve önceki doğrulanmış W6 ile **bit düzeyinde aynı
19×32.000 FP32 skor**; 4.980.736 B aktif KV GPU'da. Her süreç tavan
testini geçti; OOM kill yok. Sonuç önceki pratik Q6_K kontrolüne yetişmiyor.

**TinyLlama W4 doğruluk kontrolü:** iki paket cache'i de sıfır, aynı
RTX 4090, ayrıca süreç belleği tavanı uygulanmadı. 22 katman, her geçişte
154 projeksiyon, 4 prompt tokenı + 4 çıktı: `[278,4046,29889,13]`.
Dört geçişte 1.232 kaynak açılışı. Tüm 224.000 FP32 skor bağımsız yoğun
W4 referansına rtol=atol=0,002 içinde uydu; 7/7 argmax, en büyük mutlak
fark 0,00001431. Temiz kopyadan açık üretim komutu da sıfır cache ile
`The sky is` girdisine aynı dört ID'yi (`the limit.\n`) verdi.
Bu koşu bir TinyLlama hız ölçümü değildir.

**Hata ve kaynak testleri:** Gerçek liburing queue init/exit çağrıları
test binary'sinde ayrı sayıldı, runtime sayacıyla eşleşti. Eski kod altı
parçalı tek aşamada beklenen bir yerine altı açılışla negatif kontrolde kaldı.
Cache isabeti, geç residual CRC, eksik residual, zorunlu base hatası ve
yarıda kesilen GPU tüketicisi ayrı sınanır. İlk ağırlık upload'ından sonra
test dosyası değiştirilirse ikinci SSD girişimi **başka bayt okunmadan**
reddedilmeli ve oturum tekrar kullanılamamalı. Her dönüşte/hatada açık
kuyruk ve FD sayısı denetlenir.

## Kullanım ve tekrar

`scripts/generate_packed.py` komutuna `--reuse-stage-source` eklenir;
sıfır, sabit veya kompakt önbellekle kullanılabilir. Örneğin [mevcut
çevrimdışı üretim komutunda](PACKET_PREFILL.md#kendi-metninle-çalıştırma)
`--prefix 3 --cache-mib 256 1280 --compact-ram --reuse-stage-source`.
Ölçülen kaynak `5e409a5`. Ubuntu'da tekrar:

```sh
E=/home/ilkergalipatak/harpq-stageio.TTTuRI
B=/home/ilkergalipatak/harpq-budget.Vff0L5
C=/home/ilkergalipatak/harpq-compact.SwNGQu
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA
T=/home/ilkergalipatak/harpq-st.gKCN4t
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB="$E/src/build/cuda/native/cuda/libharpq_torch_projection.so"
cd "$E/verified"
PYTHONPATH=src "$PY" scripts/audit_stage_source.py --root "$B" --prior "$C/clean-audit.json" \
  --ids "$Q/protocol/ids.npy" --library "$LIB" --tiny "$T" --tiny-run "$E/tiny" \
  --output "$E/replay-new.json"
```

Çıktı adı yeni olmalı. Yeniden ölçmek için aynı bellek servisi protokolünü
kullan; `scripts/budget_scope.py --compact-ram --sources packet` veya
`--sources stage`. Dört ayrı ve yeni çıktı dizini kullan, eski kanıtı
değiştirme. Bağımsız temiz kaynak replay SHA-256:
`1ce8a72eb1b18385c7418e4f29493faa3e21a553f11064b7864fa953e74418d1`.
